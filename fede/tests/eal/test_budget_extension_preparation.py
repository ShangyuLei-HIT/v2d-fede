from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import prepare_eal_budget_extension as extension
from fede.eal.comparison import build_comparison, validate_plan
from fede.eal.scenes.contracts import file_sha256
from fede.eal.scenes.generator import write_new_json
from fede.eal.schema import sha256
from tools.prepare_eal_comparison import inspect


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def frozen_matrix():
    return build_comparison(json.loads((ROOT / "configs/eal/aspire_cap_comparison_v1.json").read_text()))


def test_budget_descendant_preserves_the_complete_ordered_physical_matrix(frozen_matrix):
    parent, _ = frozen_matrix
    before = copy.deepcopy(parent)
    child = extension.derive_plan(parent)
    validate_plan(child)
    assert parent == before
    assert child["plan_hash"] != parent["plan_hash"]
    assert extension.matrix_identity(child) == extension.matrix_identity(parent)
    assert child["counts"] == parent["counts"]
    assert child["config"]["unit_budgets"] == parent["config"]["unit_budgets"]
    for old, new in zip(parent["deployments"], child["deployments"], strict=True):
        old_limits, new_limits = old["budget"], new["budget"]
        assert new_limits["provider_timeout_seconds"] == 500
        assert new_limits["max_input_tokens_per_call"] == 400000
        assert new_limits["max_output_tokens_per_call"] == 20480
        assert new_limits["total_tokens"] == new_limits["input_tokens"] + new_limits["output_tokens"]
        for key in ("physics_ticks", "sim_seconds", "native_commands", "policy_wall_seconds",
                    "process_wall_seconds", "provider_calls", "high_level_decisions",
                    "input_tokens", "output_tokens", "physics_hz"):
            assert new_limits[key] == old_limits[key]
    # Both conditions retain their common budget in every pair, including long
    # whole-inventory tasks, while their information contracts stay distinct.
    for index in range(0, len(child["episodes"]), 2):
        first, second = child["episodes"][index:index + 2]
        assert first["budget_hash"] == second["budget_hash"]
        assert first["information_contract"] != second["information_contract"]


@pytest.mark.parametrize("mutation", [
    lambda p: p["episodes"].reverse(),
    lambda p: p["episodes"][0].update(execution_seed=99),
    lambda p: p["scenes"][0]["work_order"]["targets"][0].update(target_id="other"),
    lambda p: p["deployments"][0]["budget"].update(physics_ticks=99),
    lambda p: p["deployments"][0]["budget"].update(policy_wall_seconds=99),
    lambda p: p["config"]["unit_budgets"]["logistics_sorting"].update(output_tokens=65536),
    lambda p: p["config"]["unit_budgets"]["tote_exchange"].update(input_tokens=16000000),
])
def test_invariant_identity_detects_order_targets_seeds_and_unapproved_budget_changes(frozen_matrix, mutation):
    parent, _ = frozen_matrix
    other = copy.deepcopy(parent)
    mutation(other)
    assert extension.matrix_identity(other) != extension.matrix_identity(parent)


def _synthetic_preparation(tmp_path, monkeypatch, frozen_matrix):
    # tmp_path is configured by this repository under runs/test/pytest. Nothing
    # here claims real native validation; fake compiled manifests exercise the
    # preparation's identity/byte-preservation boundaries only.
    monkeypatch.setattr(extension, "ROOT", tmp_path)
    monkeypatch.setattr(extension, "load_scene", lambda path: json.loads(Path(path).read_text()))
    runs = tmp_path / "runs"
    parent_dir = runs / "parent"
    parent_dir.mkdir(parents=True)
    parent, specs = copy.deepcopy(frozen_matrix)
    for name, spec in specs.items():
        write_new_json(parent_dir / "scene_specs" / (name + ".json"), spec)
    write_new_json(parent_dir / "plan.json", parent)
    for agent in parent["config"]["agents"]:
        write_new_json(parent_dir / "integrations" / (agent + ".example.json"), {
            "schema": "fede.eal.comparison_integration.v1", "agent": agent,
            "plan_hash": parent["plan_hash"], "status": "not_attached",
            "effective_budget_hashes": {row["deployment_id"]: sha256(row["budget"])
                                        for row in parent["deployments"]}})
    files = {path.relative_to(parent_dir).as_posix(): file_sha256(path)
             for path in parent_dir.rglob("*.json")}
    write_new_json(parent_dir / "preparation_manifest.json", {
        "schema": "fede.eal.comparison_preparation.v1", "plan_hash": parent["plan_hash"], "files": files})
    materialization = {"schema": "fede.eal.comparison_materialization.v1",
                       "plan_hash": parent["plan_hash"], "deployments": {}}
    for row in parent["deployments"]:
        name = row["deployment_id"]
        directory = runs / "compiled" / name
        write_new_json(directory / "scene_spec.json", specs[name])
        write_new_json(directory / "scene_manifest.json", {
            "scene_spec_path": "scene_spec.json", "scene_content_hash": sha256(specs[name]),
            "task": {"id": next(scene["task"] for scene in parent["scenes"]
                                if scene["scene_id"] == row["scene_id"])}})
        materialization["deployments"][name] = str(directory / "scene_manifest.json")
    materialization_path = runs / "compiled" / "materialization.json"
    write_new_json(materialization_path, materialization)
    return parent_dir, materialization_path, runs / "descendant"


def test_preparation_preserves_parent_bytes_and_reuses_exact_materialized_paths(tmp_path, monkeypatch, frozen_matrix):
    parent, materialization, output = _synthetic_preparation(tmp_path, monkeypatch, frozen_matrix)
    before = {path: path.read_bytes() for path in parent.rglob("*.json")}
    old_material = json.loads(materialization.read_text())
    result = extension.prepare(parent, materialization, output)
    assert result["agent_requests_sent"] == 0 and result["native_execution"] is False
    assert (output / "parent_plan.json").read_bytes() == before[parent / "plan.json"]
    for path, payload in before.items():
        assert path.read_bytes() == payload
    child = json.loads((output / "plan.json").read_text())
    new_material = json.loads((output / "materialization.json").read_text())
    assert new_material["deployments"] == old_material["deployments"]
    assert new_material["plan_hash"] == child["plan_hash"]
    delta = json.loads((output / "protocol_delta.json").read_text())
    assert delta["parent_plan_hash"] == old_material["plan_hash"]
    assert delta["matrix_identity"] == delta["descendant_matrix_identity"]
    assert delta["user_authorization"]["source"] == "user_message_20261026"
    reference = delta["pinned_aspire_budget_reference"]
    assert reference["max_completion_tokens"]["value"] == 20480
    assert reference["request_timeout_seconds"]["value"] == 500
    assert reference["trial_wall_seconds"]["value"] == 1000
    assert reference["reasoning_effort"]["value"] == "medium"
    assert reference["multiturn_limit"]["value"] == 10
    units = delta["physical_unit_budget_contract"]
    assert units["long_scene_target_counts"] == {"logistics_sorting": 17, "tote_exchange": 8}
    for scene in child["scenes"]:
        count = scene["work_order"]["target_count"]
        unit = child["config"]["unit_budgets"][scene["task"]]
        for key in ("input_tokens", "output_tokens", "provider_calls", "policy_wall_seconds", "sim_seconds"):
            assert scene["budget"][key] == unit[key] * count
    assert len(delta["materialization_closure"]) == 24
    assert inspect(output)["plan_hash"] == child["plan_hash"]
    with pytest.raises(FileExistsError):
        extension.prepare(parent, materialization, output)


def test_tampered_parent_preparation_is_rejected_before_publication(tmp_path, monkeypatch, frozen_matrix):
    parent, materialization, output = _synthetic_preparation(tmp_path, monkeypatch, frozen_matrix)
    target = next((parent / "scene_specs").glob("*.json"))
    target.write_text(target.read_text() + "\n")
    with pytest.raises(ValueError, match="parent preparation evidence changed"):
        extension.prepare(parent, materialization, output)
    assert not output.exists()


def test_materialization_with_changed_physical_spec_is_rejected_before_publication(tmp_path, monkeypatch, frozen_matrix):
    parent, materialization, output = _synthetic_preparation(tmp_path, monkeypatch, frozen_matrix)
    material = json.loads(materialization.read_text())
    path = Path(next(iter(material["deployments"].values()))).parent / "scene_spec.json"
    spec = json.loads(path.read_text())
    spec["embodiment"]["id"] = "pal_tiago_dual"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="materialized physical deployment changed"):
        extension.prepare(parent, materialization, output)
    assert not output.exists()
