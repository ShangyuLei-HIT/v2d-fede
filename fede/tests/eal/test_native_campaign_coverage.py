"""Formal coverage cannot be replaced by a count of narrow certified samples."""
import copy

import pytest

from tools import run_eal_native_campaign as driver


def band():
    return {"schema": "fede.eal.working_height_band_measurement.v1", "stage_sha256": "sha256:" + "a" * 64,
        "prim_path": "/World/Robot", "meters_per_unit": 1., "range_m": [.4, 1.05],
        "lower_bound_m": .4, "upper_bound_m": 1.05,
        "reference_pose": "conservative_canonical_calf_shell_and_native_settled_shoulders",
        "lower_landmark": {"prim_paths": ["/World/Robot/left_knee_link", "/World/Robot/right_knee_link"],
            "body_bounds_m": [[[0, 0, .02], [1, 1, .3947]], [[0, 0, .02], [1, 1, .3946]]], "raw_height_m": .3947},
        "upper_landmark": {"prim_paths": ["/World/Robot/left_shoulder_pitch_link", "/World/Robot/right_shoulder_pitch_link"],
            "points_world_m": [[0, 0, 1.05278], [0, 0, 1.05708]], "raw_height_m": 1.05278},
        "rounding": {"step_m": .01, "lower": "ceil_to_centimetre", "upper": "floor_to_centimetre"},
        "native_reference": {"simulation_time_s": 10.002, "files": {"standing.json": "sha256:" + "c" * 64}}}


def spec(index=0):
    return {"task": {"id": "logistics_sorting"},
        "entities": [
            {"task_role": "supply_fixture", "geometry": {"station": "feed_trough",
                "source_bounds": [[0, 0, 0], [1, 2, 1]]}},
            {"task_role": "parcel", "asset_id": "parcel", "geometry": {"dimensions": [.1, .2, .3]}},
            *[{"task_role": "distractor", "asset_id": "clutter_" + str(category),
               "geometry": {"simready_clutter": True, "category": "category_" + str(category)}}
              for category in range(3 + index % 2)]],
        "inventory": {"target_entity_ids": list(range(4 + index % 2))},
        "task_binding": {"source": {"stage_sha256": "sha256:" + "a" * 64},
            "functional_heights": {
                "robot_height_measurement": {"stage_sha256": "sha256:" + "a" * 64,
                    "prim_path": "/World/Robot", "bounds_m": [[0., 0., .0006], [.3, .4, 1.3206]],
                    "height_m": 1.32, "meters_per_unit": 1.},
                "working_height_band_measurement": band(),
                "sampling": {"mode": "independent_per_station", "range_m": [.4, 1.05],
                    "range_basis": "measured_calf_upper_to_settled_shoulder_band",
                    "controller_reachability_clamping": False},
                "stations": {name: {"station_subseed": index * 2 + ordinal,
                    "working_surface_height_m": (.42, .72, 1.02)[(index // divisor) % 3],
                    "working_surface_z_m": (.42, .72, 1.02)[(index // divisor) % 3]}
                    for ordinal, (name, divisor) in enumerate((("feed_trough", 1), ("belt_platform", 3))) }},
            "station_transforms": {"feed_trough": {
            "height_delta": .01 * (index % 3), "yaw": .01, "support_design": "pad"}},
            "clutter": {"placed_count": 3 + index % 2}}}


def records(tmp_path, *, varied_size, change=None):
    result = []
    for index in range(20):
        document = spec(index)
        document["entities"][1]["asset_id"] = "parcel_" + str(index % 2)
        if varied_size:
            document["entities"][0]["geometry"]["source_bounds"][1][0] += index % 2
        if change:
            change(document, index)
        root = tmp_path / str(index)
        driver.write_new(root / "scene_spec.json", document)
        manifest = {"scene_spec_path": "scene_spec.json", "scene_spec_hash": driver.canonical_hash(document)}
        if document["task_binding"].get("functional_heights"):
            audit = {"status": "passed", "functional_heights": {
                **copy.deepcopy(document["task_binding"]["functional_heights"]), "status": "passed"}}
            driver.write_new(root / "fidelity/audit.json", audit)
            manifest.update(sidecars={"fidelity": "fidelity/audit.json"},
                            files={"fidelity/audit.json": driver.file_sha256(root / "fidelity/audit.json")})
        driver.write_new(root / "scene_manifest.json", manifest)
        result.append({"item": {"item_id": str(index), "profile": ("clean", "randomized", "stress")[index % 3]},
            "scene": {"manifest": str(root / "scene_manifest.json"),
                "manifest_sha256": driver.file_sha256(root / "scene_manifest.json"), "scene_content_hash": str(index)}})
    return result


def test_twenty_narrow_samples_do_not_pass_formal_equipment_coverage(tmp_path):
    result = driver.formal_coverage(records(tmp_path, varied_size=False))
    assert result["checks"]["twenty_distinct_certified_scenes"]
    assert result["checks"]["three_height_values"]
    assert not result["checks"]["different_functional_horizontal_geometry"]
    assert not result["passed"]


def test_full_declared_axes_pass_but_tampered_spec_does_not(tmp_path):
    rows = records(tmp_path, varied_size=True)
    coverage = driver.formal_coverage(rows)
    assert coverage["passed"]
    assert coverage["observed"]["clutter_presence"] == [True]
    assert coverage["observed"]["optional_category_presence"]["present_and_absent_members"] == ["category_3"]
    assert coverage["all_core_equipment_family_completion_claimed"] is False
    (tmp_path / "0/scene_spec.json").write_text("{}")
    result = driver.formal_coverage(rows)
    assert not result["passed"]
    assert not result["checks"]["evidence_readable"]


def test_optional_variation_never_relaxes_three_categories_per_scene(tmp_path):
    rows = records(tmp_path, varied_size=True)
    path = tmp_path / "0/scene_spec.json"
    document = driver.read(path)
    document["entities"] = document["entities"][:-1]
    path.write_text(__import__("json").dumps(document))
    manifest_path = path.with_name("scene_manifest.json")
    manifest = driver.read(manifest_path)
    manifest["scene_spec_hash"] = driver.canonical_hash(document)
    manifest_path.write_text(__import__("json").dumps(manifest))
    rows[0]["scene"]["manifest_sha256"] = driver.file_sha256(manifest_path)
    coverage = driver.formal_coverage(rows)
    assert not coverage["passed"]
    assert not coverage["checks"]["every_scene_has_three_clutter_categories"]


def test_pose_appearance_and_support_height_never_count_as_horizontal_family():
    first = spec()
    second = copy.deepcopy(first)
    second["visual"] = {"colour": "red"}
    second["entities"][0]["geometry"]["source_bounds"][1][2] += 1
    second["task_binding"]["station_transforms"]["feed_trough"].update(
        height_delta=.9, yaw=.3, translation=[2, 3], support_design="pedestal")
    assert driver.coverage_features(first)["functional_horizontal_geometry"] == driver.coverage_features(second)["functional_horizontal_geometry"]


def test_duplicate_scene_identity_cannot_satisfy_twenty_distinct_samples(tmp_path):
    rows = records(tmp_path, varied_size=True)
    rows[-1]["scene"]["scene_content_hash"] = rows[0]["scene"]["scene_content_hash"]
    assert not driver.formal_coverage(rows)["checks"]["twenty_distinct_certified_scenes"]


def test_support_deltas_are_never_absolute_height_range_evidence(tmp_path):
    rows = records(tmp_path, varied_size=True, change=lambda document, index:
                   document["task_binding"].pop("functional_heights"))
    coverage = driver.formal_coverage(rows)
    assert len(coverage["observed"]["primary_support_delta_values_m"]) == 3
    assert not coverage["checks"]["three_height_values"]
    assert not coverage["checks"]["sorting_absolute_height_evidence"]
    assert not coverage["passed"]


def test_each_station_requires_three_strata_not_merely_three_close_heights(tmp_path):
    def narrow(document, index):
        station = document["task_binding"]["functional_heights"]["stations"]["belt_platform"]
        station.update(working_surface_height_m=.72 + index*.001, working_surface_z_m=.72 + index*.001)
    coverage = driver.formal_coverage(records(tmp_path, varied_size=True, change=narrow))
    assert coverage["checks"]["three_height_values"]
    assert coverage["checks"]["feed_trough_three_absolute_height_strata"]
    assert not coverage["checks"]["belt_platform_three_absolute_height_strata"]
    assert not coverage["passed"]


def test_range_cannot_shrink_to_a_native_reachable_band(tmp_path):
    def shrink(document, index):
        document["task_binding"]["functional_heights"]["sampling"]["range_m"] = [.5, 1.2]
    coverage = driver.formal_coverage(records(tmp_path, varied_size=True, change=shrink))
    assert not coverage["checks"]["sorting_absolute_height_evidence"]
    assert not coverage["passed"]


def test_height_sidecar_is_hash_bound_and_measured_values_must_match(tmp_path):
    rows = records(tmp_path, varied_size=True)
    path = tmp_path / "0/fidelity/audit.json"
    audit = driver.read(path)
    audit["functional_heights"]["stations"]["feed_trough"]["working_surface_height_m"] += .05
    path.write_text(__import__("json").dumps(audit))
    assert not driver.formal_coverage(rows)["checks"]["evidence_readable"]
    manifest_path = tmp_path / "0/scene_manifest.json"
    manifest = driver.read(manifest_path)
    manifest["files"]["fidelity/audit.json"] = driver.file_sha256(path)
    manifest_path.write_text(__import__("json").dumps(manifest))
    rows[0]["scene"]["manifest_sha256"] = driver.file_sha256(manifest_path)
    coverage = driver.formal_coverage(rows)
    assert coverage["checks"]["evidence_readable"]
    assert not coverage["checks"]["sorting_absolute_height_evidence"]


def test_shared_subseed_cannot_claim_independent_station_sampling(tmp_path):
    def correlate(document, index):
        stations = document["task_binding"]["functional_heights"]["stations"]
        stations["belt_platform"]["station_subseed"] = stations["feed_trough"]["station_subseed"]
    coverage = driver.formal_coverage(records(tmp_path, varied_size=True, change=correlate))
    assert not coverage["checks"]["sorting_absolute_height_evidence"]
    assert not coverage["passed"]


def test_finite_strata_report_does_not_certify_continuous_range(tmp_path):
    coverage = driver.formal_coverage(records(tmp_path, varied_size=True))
    assert coverage["passed"]
    assert coverage["continuous_full_height_range_native_qualification_claimed"] is False
    for station in ("feed_trough", "belt_platform"):
        evidence = coverage["observed"]["sorting_absolute_work_heights"][station]
        assert evidence["covered_strata"] == [0, 1, 2]
        assert not evidence["lower_landmark_endpoint_observed"]
        assert not evidence["upper_landmark_endpoint_observed"]


@pytest.mark.parametrize("field,value", [("stage_sha256", "sha256:" + "b" * 64),
                                        ("height_m", 1.1), ("meters_per_unit", .01)])
def test_robot_upper_bound_requires_source_identity_bbox_and_metre_units(tmp_path, field, value):
    def invalidate(document, index):
        document["task_binding"]["functional_heights"]["robot_height_measurement"][field] = value
    coverage = driver.formal_coverage(records(tmp_path, varied_size=True, change=invalidate))
    assert not coverage["checks"]["sorting_absolute_height_evidence"]
    assert not coverage["passed"]


def test_measured_lower_and_upper_endpoints_are_retained_in_distribution(tmp_path):
    def endpoints(document, index):
        for name, divisor in (("feed_trough", 1), ("belt_platform", 3)):
            value = (.4, .725, 1.05)[(index // divisor) % 3]
            document["task_binding"]["functional_heights"]["stations"][name].update(
                working_surface_height_m=value, working_surface_z_m=value)
    coverage = driver.formal_coverage(records(tmp_path, varied_size=True, change=endpoints))
    assert coverage["passed"]
    for evidence in coverage["observed"]["sorting_absolute_work_heights"].values():
        assert evidence["covered_strata"] == [0, 1, 2]
        assert evidence["lower_landmark_endpoint_observed"]
        assert evidence["upper_landmark_endpoint_observed"]


def test_formal_quota_keeps_original_order_until_coverage_is_met(monkeypatch):
    task = driver.TASKS[0]
    planned = [{"item": {"task": task, "item_id": str(index)}} for index in range(23)]
    records = {str(index): {"item": planned[index]["item"], "status": "certified"} for index in range(20)}
    plan = {"requests": planned, "certified_target_per_task": 20}
    monkeypatch.setattr(driver, "formal_coverage", lambda rows: {"passed": len(rows) >= 21})
    assert [row["item"]["item_id"] for row in driver.pending_rows(plan, records)] == ["20", "21", "22"]
    records["20"] = {"item": planned[20]["item"], "status": "certified"}
    assert driver.pending_rows(plan, records) == []


@pytest.mark.parametrize("change", ["legacy", "raw_lower", "raw_upper", "source", "rounding", "native_missing", "clamped"])
def test_landmark_band_derivation_cannot_be_replaced_by_legacy_or_reachability(change):
    document = spec()
    heights = document["task_binding"]["functional_heights"]
    measurement = heights["working_height_band_measurement"]
    if change == "legacy":
        del heights["working_height_band_measurement"]
        heights["sampling"]["range_m"] = [0., 1.32]
    elif change == "raw_lower":
        measurement["lower_landmark"]["raw_height_m"] = .2
    elif change == "raw_upper":
        measurement["upper_landmark"]["points_world_m"][0][2] = 1.2
    elif change == "source":
        measurement["stage_sha256"] = "sha256:" + "b" * 64
    elif change == "rounding":
        measurement["rounding"]["upper"] = "ceil_to_centimetre"
    elif change == "native_missing":
        measurement["native_reference"]["files"] = {}
    else:
        heights["sampling"]["controller_reachability_clamping"] = True
    result = driver.sorting_height_features(document, {"status": "passed", "functional_heights": {
        **copy.deepcopy(heights), "status": "passed"}})
    assert not result["passed"]
