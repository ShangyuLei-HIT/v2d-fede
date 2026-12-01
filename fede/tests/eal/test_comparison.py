from __future__ import annotations

import json
from pathlib import Path

import pytest

from fede.eal.comparison import (
    admission_report,
    build_comparison,
    conditioned_summary,
    validate_config,
    validate_plan,
)
from fede.eal.comparison_outcomes import grade_target_set
from fede.eal.schema import sha256

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/eal/aspire_cap_comparison_v1.json"


def _plan():
    config = json.loads(CONFIG.read_text())
    plan, _ = build_comparison(config)
    return plan


def test_prepared_plan_has_the_confirmed_factorial_matrix():
    plan = _plan()
    validate_plan(plan)
    assert plan["counts"] == {
        "worlds": 12,
        "robot_deployments": 24,
        "paired_trials": 72,
        "trajectories_per_agent": 72,
        "total_trajectories": 144,
        "short_per_agent": 60,
        "long_per_agent": 12,
    }
    assert len(plan["episodes"]) == 144
    assert {row["agent"] for row in plan["episodes"]} == {"aspire", "cap"}


def test_both_tote_bodies_receive_the_same_real_compatible_workstations():
    plan, specs = build_comparison(json.loads(CONFIG.read_text()))
    for scene in plan["scenes"]:
        if scene["task"] != "tote_exchange":
            continue
        common = specs[scene["scene_id"]]
        assembly = common["task_binding"]["common_access_workstations"]
        tables = [station for station in assembly["workstations"] if station["kind"] == "dispatch_table"]
        stands = [station for station in assembly["workstations"] if station["kind"] == "reserve_pedestal"]
        assert len(tables) == (2 if scene["horizon"] == "long" else 1)
        assert len(stands) == (4 if scene["horizon"] == "long" else 2)
        assert {station["top_z_m"] for station in tables} == {.60}
        assert {station["top_z_m"] for station in stands} == {.25}
        for deployment in plan["deployments"]:
            if deployment["scene_id"] == scene["scene_id"]:
                body = specs[deployment["deployment_id"]]
                assert body["entities"] == common["entities"]
                assert body["inventory"] == common["inventory"]
                assert body["task_binding"]["common_access_workstations"] == assembly


def test_future_tote_backend_metadata_declares_ground_support_without_a_lift():
    plan = _plan()
    tote_ids = {s["scene_id"] for s in plan["scenes"] if s["task"] == "tote_exchange"}
    for deployment in plan["deployments"]:
        if deployment["scene_id"] in tote_ids:
            contract = deployment["backend_requirement"]
            assert contract["environment_support_policy"] == "ground_only_no_elevation"
            assert contract["contact_contract"].endswith("_ground_contacts_v2")
            assert "elevation_contacts" not in contract["contact_contract"]


def test_prepared_admission_requires_native_proof_for_all_bodies():
    plan = _plan()
    report = admission_report(plan)
    assert report["ready_to_launch"] is False
    assert report["blocker_counts"]["native_qualification_required"] == 24
    assert report["blocker_counts"]["budget_calibration_required"] == 48
    assert "cross_robot_backend_missing" not in report["blocker_counts"]
    assert "insufficient_distinct_spares" not in report["blocker_counts"]
    assert report["agent_requests_sent"] == 0


def test_agents_share_world_budget_and_seed_but_keep_different_information_conditions():
    plan = _plan()
    aspire, cap = plan["episodes"][:2]
    assert aspire["pair_id"] == cap["pair_id"]
    assert aspire["scene_spec_hash"] == cap["scene_spec_hash"]
    assert aspire["budget_hash"] == cap["budget_hash"]
    assert aspire["agent_seed"] == cap["agent_seed"]
    assert aspire["condition_id"] == "aspire_pinned_upstream"
    assert cap["condition_id"] == "fede_offline_data_engine"
    assert not aspire["information_contract"]["world_fact_read"]
    assert cap["information_contract"]["world_fact_read"]
    assert plan["comparison_claim"]["same_upstream_benchmark"] is False


def test_config_cannot_reapply_robot_only_rule_to_offline_cap():
    config = json.loads(CONFIG.read_text())
    config["fairness"]["private_world_facts_to_agents"] = False
    with pytest.raises(ValueError, match="fairness"):
        validate_config(config)
    config = json.loads(CONFIG.read_text())
    config["conditions"]["cap"]["agent_profile"] = "online_runtime"
    with pytest.raises(ValueError, match="information conditions"):
        validate_config(config)


def test_rehashed_episode_cannot_change_its_information_condition():
    plan = _plan()
    plan["episodes"][1]["agent_profile"] = "online_runtime"
    plan["plan_hash"] = sha256({key: value for key, value in plan.items() if key != "plan_hash"})
    with pytest.raises(ValueError, match="episode information condition"):
        validate_plan(plan)


def test_conditioned_summary_has_separate_denominators_and_never_pools_results():
    plan = _plan()
    rows = []
    for episode in plan["episodes"][:2]:
        result = grade_target_set(["unit"], [{"target_id": "unit", "status": "valid",
            "task_success": episode["agent"] == "cap", "native_execution": {"executed": True},
            "evidence_ref": "test_only_stub.json"}])
        rows.append({**result, **{key: episode[key] for key in
                     ("episode_id", "agent_profile", "condition_id", "condition_hash")}})
    summary = conditioned_summary(plan, rows)
    assert summary["pooled_success_rate"] is None
    assert summary["conditions"]["cap"]["metrics"]["planned_episodes"] == 72
    assert summary["conditions"]["cap"]["metrics"]["successful_episodes"] == 1
    assert summary["conditions"]["aspire"]["metrics"]["failed_episodes"] == 1
    rows[1]["condition_id"] = "aspire_pinned_upstream"
    with pytest.raises(ValueError, match="result information condition"):
        conditioned_summary(plan, rows)


def test_admission_requires_agent_condition_ack_and_aspire_boundary_pins():
    plan = _plan()
    common = {"revision_sha256": "sha256:" + "1" * 64, "plan_hash": plan["plan_hash"],
              "effective_budget_hashes": {scene["scene_id"]: sha256(scene["budget"]) for scene in plan["scenes"]}}
    report = admission_report(plan, integrations={"cap": common, "aspire": common})
    assert report["blocker_counts"]["agent_information_condition_not_acknowledged"] == 2
    assert report["blocker_counts"]["aspire_upstream_boundary_not_pinned"] == 1

