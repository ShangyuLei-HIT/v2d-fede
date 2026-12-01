"""Authoring/accounting unit tests; no synthetic row is native evidence."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from fede.eal.comparison import build_comparison, deployment_work_order, validate_plan
from fede.eal.comparison_campaign import _run_episodes, _target_predicates
from fede.eal.schema import sha256
from fede.eal.scenes.embodiments import deploy_scene_spec
from fede.eal.scenes.tote import sample_scene
from fede.eal.scenes.tote_full_shelf import prepare_full_shelf_spec, full_shelf_binding_report
from fede.eal.scenes.tote_floor_reach import project_floor_targets, validate_floor_projection
from fede.eal.tasks.tote_full_shelf import FullShelfToteExchangeEvaluator


@pytest.fixture(scope="module")
def authored():
    original = prepare_full_shelf_spec(sample_scene(seed=20261025, profile="randomized", split="test"))
    return original, deploy_scene_spec(original, "g1_dex3")


def test_floor_projection_keeps_every_inventory_body_product_and_geometry(authored):
    original, deployed = authored
    native = deployed["task_binding"]["native_manifest"]
    source = original["task_binding"]["native_manifest"]
    audit = validate_floor_projection(native["task_spec"])
    assert len(audit["selected_targets"]) == len(audit["skipped_targets"]) == 4
    assert {t["slot_id"] for t in audit["skipped_targets"]} == {f"shelf_slot_{i:02d}" for i in range(5, 9)}
    assert deployed["entities"] == original["entities"] and deployed["inventory"] == original["inventory"]
    for name in ("bins", "products", "inventory_products", "fixtures", "regions"):
        assert native.get(name) == source.get(name)
    assert audit["requested_goal"] == source["task_spec"]["goal"]
    assert full_shelf_binding_report(native)["valid"]
    assert deploy_scene_spec(deployed, "g1_dex3") == deployed
    for row in audit["skipped_targets"]:
        assert row["reason"]["required_palm_height_m"] > row["reason"]["maximum_native_floor_palm_height_m"] + .20
    assert audit["native_reachability_verified"] is False


def test_short_lower_goal_is_not_rewritten():
    original = sample_scene(seed=20261025, profile="randomized", split="test")
    native = deploy_scene_spec(original, "g1_dex3")["task_binding"]["native_manifest"]
    assert native["task_spec"] == original["task_binding"]["native_manifest"]["task_spec"]


def test_new_tiago_deployment_from_g1_copy_restores_requested_roster(authored):
    original,g1 = authored
    before = copy.deepcopy(g1)
    tiago = deploy_scene_spec(g1,"pal_tiago_dual")
    assert g1 == before
    assert tiago["task_binding"]["native_manifest"]["task_spec"] == original["task_binding"]["native_manifest"]["task_spec"]
    assert tiago["entities"] == g1["entities"] and tiago["inventory"] == g1["inventory"]


def test_stale_reach_certificate_cannot_survive_inventory_geometry_change(authored, tmp_path):
    from fede.eal.scenes.compiler import compile_scene
    changed = copy.deepcopy(authored[1])
    changed["task_binding"]["native_manifest"]["bins"][0]["position_xyz"][2] += .10
    with pytest.raises(ValueError,match="inventory geometry"):
        deploy_scene_spec(changed,"g1_dex3")
    with pytest.raises(ValueError,match="inventory geometry"):
        compile_scene(changed,tmp_path/"stale_reach")


def test_ik_miss_remains_selected_unknown_instead_of_false_unreachable(monkeypatch):
    from fede.eal.scenes import tote_floor_reach as reach
    from fede.eal.g1_kinematics import G1Kinematics
    def missed(self, targets, joints, **kwargs):
        return {}, {"converged":False,"position_errors_m":{"left":.02,"right":.02},
                    "rotation_errors_rad":{"left":.1,"right":.1}}
    reach._assess_target.cache_clear()
    with monkeypatch.context() as temporary:
        temporary.setattr(G1Kinematics, "solve", missed)
        source = prepare_full_shelf_spec(sample_scene(seed=20261025, profile="randomized", split="test"))
        result = deploy_scene_spec(source, "g1_dex3")
    reach._assess_target.cache_clear()
    audit = result["task_binding"]["native_manifest"]["task_spec"]["floor_target_projection"]
    assert len(audit["selected_targets"]) == 4
    assert all(audit["target_qualifications"][t["old_bin_id"]]["status"] == "unknown" for t in audit["selected_targets"])


@pytest.mark.parametrize("tamper", ["goal", "requested_hash", "unknown_skip", "duplicate_skip"])
def test_frozen_projection_rejects_goal_hash_partition_or_unknown_tampering(authored, tamper):
    task = copy.deepcopy(authored[1]["task_binding"]["native_manifest"]["task_spec"])
    audit = task["floor_target_projection"]
    if tamper == "goal": task["goal"]["targets"].pop()
    elif tamper == "requested_hash": audit["requested_goal_sha256"] = "sha256:" + "0"*64
    elif tamper == "unknown_skip": audit["skipped_targets"][0]["status"] = "unknown"
    else: audit["skipped_targets"].append(copy.deepcopy(audit["skipped_targets"][0]))
    if tamper != "requested_hash":
        audit["projection_sha256"] = sha256({k:v for k,v in audit.items() if k != "projection_sha256"})
    with pytest.raises(ValueError): validate_floor_projection(task)


def test_full_inventory_is_required_and_collateral_damage_is_not_ignored(authored):
    task = authored[1]["task_binding"]["native_manifest"]["task_spec"]
    audit = task["floor_target_projection"]
    # Deliberately incomplete synthetic protocol rows test only the global
    # inventory guard. They cannot supply any successful grasp/placement.
    state = {"products":{},"bins":{},"terminal_receipts":[]}
    judge = FullShelfToteExchangeEvaluator(task)
    judge.observe({"sample_id":"missing_full_inventory","world_fact":{"tote_exchange":state}})
    assert "global product inventory differs" in " ".join(judge.errors)
    state["products"] = {identity:{"damaged":False,"recoverable":True} for identity in audit["inventory_product_ids"]}
    state["bins"] = {identity:{} for identity in audit["inventory_bin_ids"]}
    # The default upper boxes are empty. The global guard still visits every
    # product independently of the selected per-target scorer projections.
    victim = audit["inventory_product_ids"][0];state["products"][victim]["damaged"] = True
    judge = FullShelfToteExchangeEvaluator(task)
    judge.observe({"sample_id":"collateral_damage","world_fact":{"tote_exchange":state}})
    result = judge.result()
    assert "full_inventory_product_integrity:" + victim in result["terminal_failures"]
    assert result["task_success"] is False
    assert result["selected_target_count"] == 4 and result["requested_target_count"] == 8


def test_deployment_orders_budgets_and_native_accounting_use_selected_denominator():
    root = Path(__file__).resolve().parents[2]
    plan, _ = build_comparison(json.loads((root/"configs/eal/aspire_cap_comparison_v1.json").read_text()))
    scene = next(s for s in plan["scenes"] if s["scene_id"] == "tote_exchange_s06")
    body = next(d for d in plan["deployments"] if d["deployment_id"] == "tote_exchange_s06__g1_dex3")
    order = deployment_work_order(scene, body)
    assert scene["work_order"]["target_count"] == 8 and order["target_count"] == 4
    assert body["target_condition"] == "authored_floor_reachable_subset_v1"
    assert body["cross_robot_identical_target_roster"] is False
    assert body["budget"]["sim_seconds"] == scene["budget"]["sim_seconds"] / 2
    assert {e["work_order_hash"] for e in plan["episodes"] if e["deployment_id"] == body["deployment_id"]} == {sha256(order)}
    verdict = {"task_success":False,"judgement":{"target_results":{
        t["slot_id"]:{"task_success":False} for t in order["targets"]}}}
    rows = _target_predicates({**scene,"work_order":order},verdict,"synthetic_accounting_only")
    assert len(rows) == 4 and not any(r["task_success"] for r in rows)
    validate_plan(plan)


def test_no_eligible_authored_roster_never_launches_native(authored, tmp_path):
    from fede.eal.scenes.compiler import compile_scene
    spec = copy.deepcopy(authored[0])
    # One analytically impossible candidate world, authored before deployment.
    for row in spec["task_binding"]["native_manifest"]["bins"]:
        if row.get("shelf_slot_id"): row["position_xyz"][2] += 3.
    deployed = deploy_scene_spec(spec, "g1_dex3")
    assert deployed["task_binding"]["native_manifest"]["task_spec"]["floor_target_projection"]["status"] == "no_eligible_targets"
    with pytest.raises(ValueError, match="No eligible"):
        compile_scene(deployed,tmp_path/"must_not_exist")
    episode = {"episode_id":"noeligible","launchable":False,"pair_id":"p","launch_order":["cap"],"agent":"cap"}
    _run_episodes({"scenes":[],"deployments":[],"episodes":[episode]},tmp_path,{}, {},{"noeligible"},
                  lambda *a,**kw:pytest.fail("Empty floor roster started a native worker"))
    assert not (tmp_path/"must_not_exist").exists()


def test_new_subset_grader_counts_only_selected_and_keeps_old_eight_target_contract():
    from test_tote_full_shelf import full_fixture
    from fede.eal.tasks.tote_exchange import evaluate_tote_exchange
    scene, native, old_task, observations = full_fixture()
    # This is the existing synthetic evaluator unit fixture, not physical
    # execution evidence. Fill its background records to exercise strict full
    # inventory presence in the separately authored subset contract.
    projected = deploy_scene_spec(scene,"g1_dex3")["task_binding"]["native_manifest"]["task_spec"]
    for observation in observations:
        bins = observation["world_fact"]["tote_exchange"]["bins"]
        for body in native["bins"]:
            bins.setdefault(body["id"], {"position":body["position_xyz"],
                "quaternion_xyzw":body["rotation_xyzw"],"linear_velocity":[0,0,0],
                "angular_velocity":[0,0,0],"support_id":body.get("shelf_slot_id"),"held_by":[]})
    old = evaluate_tote_exchange(observations,old_task)
    new = evaluate_tote_exchange(observations,projected)
    assert old["task_success"] and old["target_count"] == 8
    assert new["task_success"] and new["target_count"] == 4
    assert new["completed_target_count"] == 4 and new["requested_target_count"] == 8
    assert len(new["skipped_targets"]) == 4 and new["historical_entire_shelf_task_success_claimed"] is False
    invalid = copy.deepcopy(observations)
    del invalid[-1]["world_fact"]["tote_exchange"]["bins"][projected["floor_target_projection"]["skipped_targets"][0]["old_bin_id"]]
    assert evaluate_tote_exchange(invalid,projected)["status"] == "infrastructure_incomplete"
