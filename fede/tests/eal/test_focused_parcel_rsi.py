"""CPU orchestration evidence only; test doubles are not robot trajectories."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fede.eal.comparison import build_comparison
from fede.eal.comparison_campaign import integration_revision
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.rsi.round_archive import RoundArchive, snapshot_agent, write_once
from tools.fede import focused_parcel_rsi as focused

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def plan():
    return build_comparison(json.loads((ROOT / "configs/eal/aspire_cap_comparison_v1.json").read_text()))[0]


def test_roster_is_only_s01_parcel020_four_roots(plan):
    rows = focused.focused_episodes(plan)
    assert len(rows) == 4
    assert {r["repetition"] for r in rows} == {1}
    assert {r["scene_id"] for r in rows} == {"logistics_sorting_s01"}
    changed = copy.deepcopy(plan)
    changed["scenes"][0]["work_order"]["targets"][0]["entity_id"] = "parcel_001"
    with pytest.raises(ValueError, match="parcel_020"):
        focused.focused_episodes(changed)


def test_threshold_counts_invalid_slots_and_requires_complete_round():
    rows = [{"episode_id": str(i), "agent": "cap" if i < 2 else "aspire",
             "valid_for_metrics": True, "task_success": i < 3} for i in range(4)]
    assert focused.round_score(rows)["target_met"]
    assert focused.round_score(rows[:3])["success_rate"] == .75
    assert not focused.round_score(rows[:3])["target_met"]
    rows[1]["valid_for_metrics"] = False
    assert focused.round_score(rows)["success_rate"] == .50
    assert not focused.round_score(rows)["target_met"]


def test_strategy_rejects_arbitrary_config_or_source_mutations():
    baseline = focused._initial_strategy([])
    assert focused.validate_strategy(baseline) == baseline
    with pytest.raises(ValueError, match="only CaP"):
        focused.validate_strategy({**baseline, "physics": {"teleport": True}})


def test_outer_update_is_bounded_and_changed_strategy_is_reused_without_call(tmp_path, monkeypatch):
    from fede.providers.base import GenerationResponse
    evidence_path = str((tmp_path / "sealed_summary.json").resolve())
    controls = {"codex_response_wait_policy": {"mode": "wait_until_terminal"}}
    write_once(tmp_path / "focused_plan.json", {"provider_controls": controls})
    monkeypatch.setattr(focused, "development_evidence", lambda output, index: {
        "split": "dev", "sealed": True, "references": [{"path": evidence_path, "sha256": sha256({})}]})
    baseline = focused._initial_strategy([])
    next_strategy = {"strategy_version": "H1", "instructions": ["Inspect the measured blocked route before changing the stance."],
        "hypothesis": "The failed standoff was unreachable.", "evidence_refs": [evidence_path],
        "expected_effect": "Reach a preflighted stance."}
    calls = []

    class Provider:
        def generate(self, request):
            calls.append(request)
            return GenerationResponse(text=json.dumps(next_strategy), model_id="gpt-6.1-sol",
                usage={"input_tokens": 30, "output_tokens": 20})

    result = focused.evolve_strategy(tmp_path, 0, baseline, provider=Provider())
    assert result == next_strategy
    assert len(calls) == 1
    assert calls[0].metadata["no_external_io"]
    assert calls[0].metadata["codex_response_wait_policy"] == controls["codex_response_wait_policy"]
    assert "Tools and external IO are forbidden" in calls[0].prompt
    assert focused.evolve_strategy(tmp_path, 0, baseline, provider=Provider()) == result
    assert len(calls) == 1


def test_ambiguous_outer_request_is_not_replayed(tmp_path, monkeypatch):
    write_once(tmp_path / "focused_plan.json", {"provider_controls": {}})
    monkeypatch.setattr(focused, "development_evidence", lambda output, index: {"references": []})
    calls = []

    class Provider:
        def generate(self, request):
            calls.append(request)
            raise RuntimeError("connection lost after submit")

    with pytest.raises(RuntimeError, match="connection lost"):
        focused.evolve_strategy(tmp_path, 0, focused._initial_strategy([]), provider=Provider())
    with pytest.raises(RuntimeError, match="do not replay"):
        focused.evolve_strategy(tmp_path, 0, focused._initial_strategy([]), provider=Provider())
    assert len(calls) == 1


def test_four_native_dispatches_frozen_receipts_seals_and_resume(tmp_path, plan, monkeypatch):
    # Use real round and native grading code. Replace only simulator invocation
    # and native media/process certification with explicit CPU-only fixtures.
    focused._install_pyarrow_overlay(tmp_path)
    output = tmp_path / "campaign"
    write_once(output / "source_plan.json", plan)
    episodes = focused.focused_episodes(plan)
    write_once(output / "materialized_deployments.json", {
        row["deployment_id"]: {"scene_manifest": "cpu-only.json", "scene_manifest_sha256": sha256({}),
            "scene_content_hash": sha256({}), "deployment_spec_hash": sha256({})} for row in episodes})
    source = tmp_path / "fixture_agent.py"
    source.write_text("def sorting(o): return None\ndef tote(o,p): return None\n")
    contract = {"provider_kind": "codex_cli", "model_id": "gpt-6.1-sol",
        "context_window_tokens": 500000, "model_max_output_tokens": 500000,
        "provider_timeout_seconds": 180, "output_limit_parameter": None,
        "output_limit_enforcement": "observed_after_response", "model_output_limit_known": False,
        "limits_source": "CPU fixture"}
    integrations, snapshots = {}, {}
    for agent in focused.AGENTS:
        condition = plan["config"]["conditions"][agent]
        integration = {"agent": agent, "plan_hash": plan["plan_hash"], "provider_contract": contract,
            "entrypoints": {"logistics_sorting": "fixture_agent:sorting", "tote_exchange": "fixture_agent:tote"},
            "source_files": {str(source.resolve()): file_sha256(source)},
            "agent_profile": condition["agent_profile"], "condition_id": condition["condition_id"],
            "condition_hash": sha256(condition), "effective_budget_hashes": {
                d["deployment_id"]: sha256(d["budget"]) for d in plan["deployments"]}}
        integration["revision_sha256"] = integration_revision(integration)
        integrations[agent] = integration
        archive = output / (agent + "_archive")
        snapshot = snapshot_agent(archive, tmp_path, [source.name], {"cpu_fixture": True})
        snapshots[agent] = {"archive_root": str(archive), "agent_revision": snapshot["agent_revision"]}
    config = {"round_index": 0, "integrations": integrations, "agent_snapshots": snapshots,
        "frozen_resources_hash": {a: sha256({a: "cpu-fixture"}) for a in focused.AGENTS},
        "round_ids": {a: "H0000_" + a for a in focused.AGENTS},
        "physical_episode_namespace": "cpu_mock", "source_plan_hash": plan["plan_hash"],
        "research_protocol": focused.research_protocol(plan["plan_hash"])}
    monkeypatch.setattr("fede.eal.comparison_campaign._verify_native_receipt",
        lambda directory, *args: json.loads((Path(directory) / "native_request.json").read_text()))
    calls = []

    def native_runner(scene, directory, **kwargs):
        directory = Path(directory)
        directory.mkdir(parents=True)
        physical_id = kwargs["episode_context"]["episode_id"]
        assert kwargs["episode_context"]["split"] == "dev"
        assert kwargs["journal_policy"] == focused.JOURNAL_POLICY
        calls.append(physical_id)
        write_once(directory / "native_request.json", kwargs)
        success = len(calls) != 4
        world = {"cpu_mock_only": True, "episode_id": physical_id}
        budget = {"schema": "fede.eal.native_budget_enforcement.v1", "budget_hash": kwargs["budget_hash"],
            "limits": kwargs["effective_budget"], "unsettled_physics_ticks": 0,
            "unsettled_provider_reservation": None,
            "used": {"native_commands": 1, "physics_ticks": 1, "provider_calls": 1,
                     "input_tokens": 21, "output_tokens": 13, "high_level_decisions": 1},
            "provider_usage_events": [{"usage": {"input_tokens": 21, "output_tokens": 13}}]}
        physical = {"status": "valid", "condition_id": kwargs["agent_integration"]["condition_id"],
            "task_success": success, "native_execution": {"executed": True}, "state_digest": sha256(world),
            "actions": [{"hold_ticks": 1}], "observations": [
                {"physics_tick": 0, "sim_time": 0., "world_fact": {}},
                {"physics_tick": 1, "sim_time": 1. / kwargs["effective_budget"]["physics_hz"], "world_fact": world}],
            "judgement": {"per_parcel_v3": {"parcel_020": {"sorted": success}}},
            "native_budget_enforcement": budget}
        bundle = directory / "bundle"
        write_once(bundle / "execution_result.json", physical)
        write_once(directory / "agent_trial/report.json", {"physical_episode_id": physical_id,
            "recovery_attempted": len(calls) == 3, "cpu_mock_only": True})
        result = {"status": "valid", "bundle": str(bundle), "native_execution_verification_status": "passed",
            "task": "logistics_sorting", "seed": kwargs["episode_context"]["execution_seed"],
            **kwargs["execution_binding"], "offline_task_outcome": {"status": "valid", "task_success": success, "truncated": False},
            "levels": {"V3": {"measurements": {"actions": 1}}}, "native_budget_enforcement": budget,
            "lifecycle": {"wall_seconds": .1, "process_mode": "independent_process"}, "cpu_mock_only": True}
        write_once(directory / "result.json", result)
        return result

    result = focused.run_round(output, config, native_runner=native_runner)
    assert len(calls) == len(set(calls)) == 4
    assert result["status"] == "complete"
    assert result["score"]["successes"] == 3
    assert result["score"]["target_met"]
    for agent in focused.AGENTS:
        archive = RoundArchive(snapshots[agent]["archive_root"])
        assert archive.verify_seal(config["round_ids"][agent])["status"] == "complete"
        assert json.loads((archive.directory(config["round_ids"][agent]) / "metrics.json").read_text())["N_planned"] == 2
    assert focused.run_round(output, config, native_runner=native_runner) == result
    assert len(calls) == 4
    # A source/integration error before dispatch must abort and seal BOTH
    # registered Agent ledgers, retaining all four planned roots as unexecuted.
    next_config = {**config, "round_index": 1, "physical_episode_namespace": "cpu_mock_H1",
                   "round_ids": {a: "H0001_" + a for a in focused.AGENTS}}

    def source_drift(*args):
        raise ValueError("executing source drift")

    monkeypatch.setattr(focused, "verify_integration", source_drift)
    aborted = focused.run_round(output, next_config, native_runner=native_runner)
    assert aborted["status"] == "interrupted"
    assert aborted["score"]["accounted"] == 0
    assert aborted["score"]["planned"] == 4
    assert "source drift" in aborted["stop"]["reason"]
    assert len(calls) == 4
    for agent in focused.AGENTS:
        RoundArchive(snapshots[agent]["archive_root"]).verify_seal(next_config["round_ids"][agent])
