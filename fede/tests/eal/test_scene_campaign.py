from __future__ import annotations

import copy
import json

import pytest

from fede.eal.scenes.contracts import canonical_hash
from fede.eal.scenes.sorting import sample_scene
from tools import run_eal_scene_campaign as campaign

FROZEN = {"source_files": {}, "asset_files": {},
          "python": {"version": "test", "implementation": "test"}, "openusd_version": None}


def plan(**kwargs):
    return campaign.plan_campaign(frozen_inputs=copy.deepcopy(FROZEN), check_reproducibility=False,
                                  requests_per_task=2, sample_only=True, **kwargs)


def test_default_frozen_matrix_has_200_requests_per_task_and_cyclic_profiles():
    manifest = campaign.plan_campaign(frozen_inputs=FROZEN)
    assert len(manifest["requests"]) == 400
    assert len({row["item_id"] for row in manifest["requests"]}) == 400
    for task in manifest["tasks"]:
        rows = [row for row in manifest["requests"] if row["task"] == task]
        assert [row["episode_seed"] for row in rows] == list(range(23000, 23200))
        assert [row["profile"] for row in rows[:6]] == ["clean", "randomized", "stress"] * 2
    assert manifest["request_budget"]["static_candidates"] == 1
    assert manifest["qualification"] == "diagnostic" and not manifest["native_execution"]
    campaign.verify_campaign_manifest(manifest)


def test_even_rehashed_matrix_override_is_rejected():
    manifest = plan()
    manifest["requests"][0]["episode_seed"] += 3
    manifest["campaign_hash"] = canonical_hash({key: value for key, value in manifest.items() if key != "campaign_hash"})
    with pytest.raises(ValueError, match="matrix"):
        campaign.verify_campaign_manifest(manifest)


def test_geometry_fingerprint_ignores_appearance_but_observes_layout():
    spec = sample_scene(seed=5)
    summary = campaign.geometry_summary(spec)
    spec["visual"]["fixture_colors"] = {"any": [1., 0., 0.]}
    assert campaign.geometry_summary(spec)["geometry_fingerprint"] == summary["geometry_fingerprint"]
    spec["entities"][0]["position"][0] += .02
    assert campaign.geometry_summary(spec)["geometry_fingerprint"] != summary["geometry_fingerprint"]


def test_sample_only_commit_and_partial_resume_preserve_prior_evidence(tmp_path, monkeypatch):
    manifest = plan(tasks=("logistics_sorting",))
    row = manifest["requests"][0]
    monkeypatch.setattr(campaign, "verify_frozen_sources", lambda *a, **k: None)
    monkeypatch.setattr(campaign, "build_request", lambda *a, **k: pytest.fail("sample-only must not compile or start native"))
    incomplete = tmp_path / "generation" / row["item_id"] / "segment_0000"
    incomplete.mkdir(parents=True)
    old = incomplete / "unfinished.jsonl"
    old.write_bytes(b'{"partial":')
    record = campaign.run_item(tmp_path, manifest, row)
    assert record["status"] == "sampled" and record["segment"].endswith("segment_0001")
    assert old.read_bytes() == b'{"partial":'
    request = json.loads((tmp_path / record["segment"] / "request.json").read_text())
    assert request["prior_incomplete_cpu_segments"] == ["segment_0000"]
    committed = campaign.completed_items(tmp_path, manifest)
    assert committed == {row["item_id"]: record}
    snapshot = (tmp_path / record["segment"] / "campaign_item.json").read_bytes()
    assert campaign.completed_items(tmp_path, manifest) == committed
    assert (tmp_path / record["segment"] / "campaign_item.json").read_bytes() == snapshot
    (tmp_path / record["segment"] / "scene_spec.json").write_text("{}")
    with pytest.raises(ValueError, match="evidence changed"):
        campaign.completed_items(tmp_path, manifest)


def test_resume_refuses_native_uncertain_tail(tmp_path):
    item = tmp_path / "generation" / "item" / "segment_0000"
    item.mkdir(parents=True)
    (item / "native_request.json").write_text("{}")
    with pytest.raises(ValueError, match="prefix reconstruction"):
        campaign._next_segment(tmp_path, "item")
    assert not (item.parent / "segment_0001").exists()


@pytest.mark.parametrize("typed, expected", [(True, "constraint_rejected"), (False, "dependency_error")])
def test_pre_sampling_constraint_is_preserved_without_hiding_dependency_errors(tmp_path, monkeypatch, typed, expected):
    from fede.eal.scenes.errors import SceneConstraintRejected
    manifest = plan(tasks=("logistics_sorting",))
    monkeypatch.setattr(campaign, "verify_frozen_sources", lambda *a, **k: None)
    def reject(**kwargs):
        error = SceneConstraintRejected if typed else ValueError
        raise error("finite clutter placement rejected" if typed else "source identity mismatch")
    monkeypatch.setattr(campaign, "sample_scene", reject)
    row = manifest["requests"][0]
    record = campaign.run_item(tmp_path, manifest, row)
    assert record["status"] == "failed" and record["failure_class"] == expected
    assert record["reproducibility"]["status"] == "not_run"
    assert campaign.completed_items(tmp_path, manifest)[row["item_id"]] == record


def test_report_counts_failed_fixed_requests_and_never_claims_native_success(tmp_path, monkeypatch):
    manifest = plan(tasks=("logistics_sorting",))
    monkeypatch.setattr(campaign, "verify_frozen_sources", lambda *a, **k: None)
    records = [campaign.run_item(tmp_path, manifest, row) for row in manifest["requests"]]
    records[1]["status"] = "failed"
    records[1]["failure_class"] = "constraint_rejected"
    report = campaign.coverage_report(manifest, records)
    task = report["tasks"]["logistics_sorting"]
    assert report["matrix_complete"] and report["all_acceptance_gates_passed"] is False
    assert report["native_certified_instances"] == 0 and report["policy_success_rate"] is None
    assert task["status_counts"] == {"sampled": 1, "failed": 1}
    assert task["failure_classes"] == {"constraint_rejected": 1}
    assert task["continuous_axes_all_sampled_candidates"]["inventory.target_count"]["count"] == 2
    path, first = campaign.publish_report(tmp_path, manifest, records)
    original = path.read_bytes()
    same, second = campaign.publish_report(tmp_path, manifest, records)
    assert same == path and first == second and path.read_bytes() == original


def test_resume_rejects_changed_explicit_seed_without_writing(tmp_path):
    manifest = plan()
    path = tmp_path / "campaign_manifest.json"
    path.write_text(json.dumps(manifest))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="frozen campaign input: seed_start"):
        campaign.prepare_campaign(tmp_path, resume=True, seed_start=99)
    assert path.read_bytes() == original


def test_quantiles_and_bins_keep_constant_axes_visible():
    constant = campaign.distribution([2, 2, 2])
    assert constant["constant"] and constant["occupied_bins"] == 1
    varied = campaign.distribution(range(200))
    assert varied["min"] == 0 and varied["max"] == 199
    assert varied["quantiles"]["0.5"] == 99.5 and varied["occupied_bins"] == 10


def test_independent_process_sampling_matches_recorded_spec(tmp_path):
    row = plan(tasks=("logistics_sorting",))["requests"][0]
    expected = campaign.scene_spec_hash(sample_scene(seed=row["episode_seed"],
        profile=row["profile"], split=row["split"]))
    first = campaign._new_process_spec_hash(row, tmp_path, 0, 30.)
    second = campaign._new_process_spec_hash(row, tmp_path, 1, 30.)
    assert first == second == expected
    assert (tmp_path / "sample_process_0.stdout").is_file()


def test_full_cpu_request_preserves_static_rejection_and_one_candidate_budget(tmp_path, monkeypatch):
    manifest = campaign.plan_campaign(tasks=("logistics_sorting",), requests_per_task=1,
        frozen_inputs=FROZEN, check_reproducibility=False)
    monkeypatch.setattr(campaign, "verify_frozen_sources", lambda *a, **k: None)
    captured = {}

    def rejected(**kwargs):
        captured.update(kwargs)
        return {"status": "failed", "failure_class": "constraint_rejected", "candidate_count": 1,
                "accepted": None, "native_candidates": 0}

    monkeypatch.setattr(campaign, "build_request", rejected)
    record = campaign.run_item(tmp_path, manifest, manifest["requests"][0])
    assert record["status"] == "failed" and record["failure_class"] == "constraint_rejected"
    assert captured["qualification"] == "diagnostic" and captured["budget"]["static_candidates"] == 1
    assert "native_qualifier" not in captured
    assert len(campaign.completed_items(tmp_path, manifest)) == 1



def test_geometry_summary_distinguishes_support_and_equipment_families():
    from fede.eal.scenes.tote import sample_scene as sample_tote

    summary = campaign.geometry_summary(sample_tote(seed=23001, profile="fixture_sku_cpu_dev"))
    assert summary["fixture_sku_families"] == {"DispatchTable": "packing_c02"}
    assert summary["support_geometry_families"]["destination"] in {"precision_shim", "leveling_pad"}
    assert campaign.geometry_summary(sample_tote(seed=23001))["fixture_sku_families"] == {
        "DispatchTable": "packing_c02"}
    spec = sample_scene(seed=23001)
    clutter = [entity for entity in spec["entities"] if entity["geometry"].get("simready_clutter")]
    summary = campaign.geometry_summary(spec)
    assert sum(summary["clutter_counts"]["categories"].values()) == len(clutter)
    assert sum(summary["clutter_counts"]["skus"].values()) == len(clutter)
    assert len(summary["clutter_counts"]["categories"]) >= 3
    assert summary["fixture_sku_families"] == {}
    assert summary["axes"]["belt_platform.extent_delta.0"] == 0


def test_clutter_coverage_counts_instances_separately_from_presence_and_unknown():
    result = campaign.clutter_coverage([
        {"clutter_counts": {"categories": {"chair": 2}, "skus": {"chair_a": 2}}},
        {"clutter_counts": {"categories": {"chair": 1, "rack": 1}, "skus": {"chair_b": 1, "rack_a": 1}}},
        {},
    ])
    assert result["sampled_candidates_with_metadata"] == 2
    assert result["sampled_candidates_without_metadata"] == 1
    chairs = result["observed_counts"]["categories"]["chair"]
    assert (chairs["instances"], chairs["scenes_present"], chairs["scenes_absent"]) == (3, 2, 0)
    sku = result["observed_counts"]["skus"]["chair_a"]
    assert (sku["instances"], sku["scenes_present"], sku["scenes_absent"]) == (2, 1, 1)
    assert sku["per_scene_count"]["min"] == 0
    assert sku["per_scene_count"]["max"] == 2
    assert result["catalog_completeness_verified"] is False
    assert campaign.clutter_coverage([{}])["status"] == "unavailable"
    assert campaign.clutter_coverage([])["observed_counts"] == {"categories": {}, "skus": {}}


def test_campaign_reports_clutter_and_sku_without_inventing_old_metadata(tmp_path, monkeypatch):
    manifest = plan(tasks=("tote_exchange",))
    monkeypatch.setattr(campaign, "verify_frozen_sources", lambda *a, **k: None)
    records = [campaign.run_item(tmp_path, manifest, row) for row in manifest["requests"]]
    for key in ("clutter_counts", "fixture_sku_families", "support_geometry_families"):
        records[0]["coverage"].pop(key)
    records[1]["coverage"]["fixture_sku_families"] = {"DispatchTable": "packing_c01"}
    report = campaign.coverage_report(manifest, records)
    task = report["tasks"]["tote_exchange"]
    assert task["fixture_sku_families"] == {"DispatchTable": {"packing_c01": 1}}
    assert task["clutter"]["sampled_candidates_with_metadata"] == 1
    assert task["clutter"]["sampled_candidates_without_metadata"] == 1
    assert "destination.extent_delta.0" in task["constant_sampled_axes"]
    assert report["all_acceptance_gates_passed"] is False
    assert report["native_certified_instances"] == 0
