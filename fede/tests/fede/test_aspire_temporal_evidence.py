"""Regression tests for observation preservation and the real six-image boundary."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.fede.aspire_temporal_evidence import (
    PROJECTION_TABLE_SCHEMA,
    _timeline,
    build_debug_evidence,
    canonical_projection_json,
    compact_projection_timeline,
    expand_projection_timeline,
    projection_rows_sha256,
)
from tools.fede.run_aspire_task_debug import image_content


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def episode(root, revision, seed, *, prefix="fixture", calls=None):
    directory = root / "revisions" / revision / "train" / f"seed_{seed}"
    frames, times = {}, {}
    for label, step in (("before", 0), ("call-0050-close_gripper_arm0", 50), ("after", 100)):
        path = directory / "media" / (label + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{prefix}-{revision}-{seed}-{label}".encode())
        frames[label] = str(path)
        times[label] = {"recorded_at_step": step, "rgb_observed_step": step,
                        "depth_observed_step": step, "robot_state_observed_step": step}
    write(directory / "public_feedback.json", {"calls": calls or [], "images": frames,
                                               "observation_steps": times, "stdout": "", "stderr": "", "error": None})
    write(directory / "result.json", {"native_success": False, "execution_complete": True})
    return directory


def observation(index, qpos):
    return {"index": index, "tool": "get_observation", "ok": True,
            "outputs": {"robot0_gripper_qpos": [qpos, -qpos], "robot0_cartesian_pos": [0.1, 0.2, 0.3, 1, 0, 0, 0, 0.4],
                        "agentview": {"images": {"rgb": [["IMAGE_ARRAY_MUST_NOT_ENTER_TIMELINE"]]}}}}


def projection_calls(count=8):
    return [{"index": 100 + index, "tool": "pixel_to_world_point", "ok": True,
             "inputs": {"args": [123.123456789123 + index, 88.987654321, 0.457891234567,
                                 "CALIBRATION_NOT_IN_FORMATTED_TIMELINE", "OTHER_CALIBRATION"]},
             "outputs": [index / 1000, 0.23456789123, -0.0]} for index in range(count)]


def projection_table():
    rows = _timeline({"calls": projection_calls()})
    packed = compact_projection_timeline(rows)
    assert len(packed) == 1 and packed[0]["schema"] == PROJECTION_TABLE_SCHEMA
    return rows, packed[0]


def test_projection_column_table_roundtrips_every_formatted_value_without_new_facts():
    rows = _timeline({"calls": projection_calls()})
    for i, row in enumerate(rows):
        row["recorded_at_step"] = i * 5
        row["observation_timing"] = {"fresh": False, "seen_at_step": 3}
    original = copy.deepcopy(rows)
    packed = compact_projection_timeline(rows)
    assert rows == original
    assert len(packed) == 1 and packed[0]["row_count"] == len(rows)
    assert len(json.dumps(packed)) < len(json.dumps(rows))
    assert canonical_projection_json(expand_projection_timeline(packed)) == canonical_projection_json(rows)
    assert packed[0]["expanded_rows_sha256"] == projection_rows_sha256(rows)
    assert "CALIBRATION_NOT_IN_FORMATTED_TIMELINE" not in json.dumps(packed)
    assert "not a native batch or API call" in packed[0]["representation"]
    assert "123.123456789123" in json.dumps(packed)


def test_projection_common_fields_compare_typed_json_including_signed_zero():
    rows = _timeline({"calls": projection_calls(6)})
    values = [1, 1.0, True, -0.0, 0.0, None]
    for row, value in zip(rows, values):
        row["ok"] = value
        row["returned_point"][0] = value
    packed = compact_projection_timeline(rows)
    assert "ok" not in packed[0]["common"] and "ok" in packed[0]["columns"]
    expanded = expand_projection_timeline(packed)
    assert canonical_projection_json(expanded) == canonical_projection_json(rows)
    assert [type(row["ok"]) for row in expanded] == [type(value) for value in values]
    assert canonical_projection_json(expanded[3]["ok"]) == "-0.0"


def test_projection_failure_unavailable_null_and_duplicate_binding_fields_are_preserved():
    calls = projection_calls(5)
    for call in calls:
        call.update(ok=False, error={"type": "ValueError", "message": "synthetic failure"})
        call["inputs"]["kwargs"] = {"u": 9}  # Both public positional and keyword pointers must survive.
        call["outputs"] = None
    rows = _timeline({"calls": calls})
    rows[-1].pop("error")  # Missing and present fields are different representation groups.
    packed = compact_projection_timeline(rows)
    assert packed[0]["row_count"] == 4 and packed[-1] == rows[-1]
    expanded = expand_projection_timeline(packed)
    assert canonical_projection_json(expanded) == canonical_projection_json(rows)
    assert expanded[0]["unavailable_scalar_inputs"]["u"] == "duplicate_positional_and_keyword_binding"
    assert expanded[0]["input_source_pointers"]["u"] == ["/calls/0/inputs/args/0", "/calls/0/inputs/kwargs/u"]


@pytest.mark.parametrize("change", ["other_position", "prefix_collision", "missing_pointer", "unknown_pointer", "bad_position"])
def test_projection_invalid_pointer_row_stays_ordinary_and_splits_contiguous_groups(change):
    rows = _timeline({"calls": projection_calls(9)})
    middle = rows[4]
    if change == "other_position":
        middle["input_source_pointers"]["u"] = ["/calls/999/inputs/args/0"]
    elif change == "prefix_collision":
        middle["input_source_pointers"]["u"] = ["/calls/40/inputs/args/0"]
    elif change == "missing_pointer":
        middle.pop("output_source_pointer")
    elif change == "unknown_pointer":
        middle["unexpected_source_pointer"] = "/calls/4/unknown"
    else:
        middle["call_position"] = True
    packed = compact_projection_timeline(rows)
    assert len(packed) == 3 and packed[1] == middle and "schema" not in packed[1]
    assert canonical_projection_json(expand_projection_timeline(packed)) == canonical_projection_json(rows)


def test_projection_compaction_preserves_nonprojection_order_and_structural_boundaries():
    rows = _timeline({"calls": projection_calls(6)})
    other = {"tool": "get_observation", "call_index": 4, "returned_public_state": {"value": 0.01}}
    rows.insert(3, other)
    packed = compact_projection_timeline(rows)
    assert packed[1] == other and len(packed) == 3
    assert canonical_projection_json(expand_projection_timeline(packed)) == canonical_projection_json(rows)
    alternating = _timeline({"calls": projection_calls(4)})
    for row in alternating[::2]:
        row["unavailable_scalar_inputs"] = {"z": "missing_argument"}
    assert compact_projection_timeline(alternating) == alternating


def test_projection_small_singleton_empty_or_nonjson_groups_are_not_compressed():
    assert compact_projection_timeline([]) == []
    rows, _ = projection_table()
    assert compact_projection_timeline(rows[:1]) == rows[:1]
    small = [{"tool": "pixel_to_world_point", "call_position": i, "call_index": i,
              "source_pointer": f"/calls/{i}", "output_source_pointer": f"/calls/{i}/outputs",
              "input_source_pointers": {}} for i in range(2)]
    assert compact_projection_timeline(small) == small
    rows[0]["returned_point"] = [float("inf"), 1, 2]
    assert compact_projection_timeline(rows)[0] == rows[0]


def test_projection_compaction_size_boundary_includes_the_table_list_delimiters():
    # Exercise both sides of the break-even boundary without assuming its location.
    accepted = rejected = 0
    for width in range(500, 1600):
        rows = [{"tool": "pixel_to_world_point", "call_position": i, "call_index": i,
                 "source_pointer": f"/calls/{i}", "output_source_pointer": f"/calls/{i}/outputs",
                 "input_source_pointers": {}, "shared": "x" * width} for i in range(2)]
        packed = compact_projection_timeline(rows)
        if packed != rows:
            assert len(json.dumps(packed, sort_keys=True)) < len(json.dumps(rows, sort_keys=True))
            accepted += 1
        else:
            rejected += 1
    assert accepted and rejected


@pytest.mark.parametrize("mutation", ["schema", "extra", "missing", "count", "bool_count", "duplicate_column",
    "overlap", "width", "pointer_rule", "prefix", "pointer_suffix", "hash", "value_type", "tool", "missing_vs_null"])
def test_projection_decoder_rejects_malformed_or_corrupted_tables(mutation):
    _rows, table = projection_table()
    if mutation == "schema":
        table["schema"] = "fede.aspire.pixel_projection_table.v999"
    elif mutation == "extra":
        table["extra"] = True
    elif mutation == "missing":
        table.pop("common")
    elif mutation == "count":
        table["row_count"] += 1
    elif mutation == "bool_count":
        table["row_count"] = True
    elif mutation == "duplicate_column":
        table["columns"].append(table["columns"][0])
    elif mutation == "overlap":
        table["common"][table["columns"][0]] = 1
    elif mutation == "width":
        table["rows"][0].append(None)
    elif mutation == "pointer_rule":
        table["pointer_encoding"]["prefix"] = "/calls/other"
    elif mutation == "prefix":
        table["common"]["source_pointer"] = "/calls/0"
    elif mutation == "pointer_suffix":
        table["common"]["input_source_pointers"]["u"] = ["not/a/suffix"]
    elif mutation == "hash":
        table["expanded_rows_sha256"] = "sha256:" + "0" * 64
    elif mutation == "value_type":
        index = table["columns"].index("call_index")
        table["rows"][0][index] = float(table["rows"][0][index])
    elif mutation == "tool":
        table["common"]["tool"] = "other"
    else:
        table["common"]["previously_missing"] = None
    with pytest.raises(ValueError):
        expand_projection_timeline([table])


@pytest.mark.parametrize("bad", [None, {}, [None], ["row"]])
def test_projection_decoder_rejects_non_timeline_values(bad):
    with pytest.raises(ValueError):
        expand_projection_timeline(bad)


def test_projection_pack_default_is_identical_and_opt_in_fits_before_primary_budget_check(tmp_path):
    calls = [observation(1, 0.02), *projection_calls(80), observation(99, 0.01)]
    episode(tmp_path, "r001", 101, calls=calls)
    default = build_debug_evidence([tmp_path], max_chars=200000, representative_mode="current")
    explicit_off = build_debug_evidence([tmp_path], max_chars=200000, representative_mode="current", compact_projection_rows=False)
    assert canonical_projection_json(default) == canonical_projection_json(explicit_off)
    compact = build_debug_evidence([tmp_path], max_chars=30000, representative_mode="current", compact_projection_rows=True)
    with pytest.raises(ValueError, match="exceeds character budget"):
        build_debug_evidence([tmp_path], max_chars=30000, representative_mode="current")
    for before, after in zip(default["evidence"], compact["evidence"]):
        assert canonical_projection_json(expand_projection_timeline(after["timeline"])) == canonical_projection_json(before["timeline"])
        assert after["timeline_representation"]["expanded_rows_sha256"] == projection_rows_sha256(before["timeline"])
    counts = compact["coverage"]["projection_row_compaction"]
    assert counts["projection_rows"] == counts["compressed_projection_rows"] == 80
    assert counts["expanded_timeline_rows"] == 82 and counts["represented_timeline_entries"] == 3
    assert counts["rows_dropped"] == 0 and compact["budget"]["primary_timelines_truncated"] is False
    assert compact["source_hashes"] == default["source_hashes"] and compact["image_paths"] == default["image_paths"]
    with pytest.raises(ValueError, match="must be boolean"):
        build_debug_evidence([tmp_path], compact_projection_rows=1)


def test_same_tools_do_not_merge_current_seed_timelines_and_six_images_have_after_and_middle(tmp_path):
    old, current = tmp_path / "old", tmp_path / "current"
    for version in range(8):
        episode(old, f"r{version:03d}", 103, prefix="old")
    calls = [observation(0, .02), {"index": 35, "tool": "close_gripper_arm0", "ok": True},
             observation(36, .018), observation(49, .018),
             {"index": 52, "tool": "get_oriented_bounding_box_from_3d_points", "ok": True,
              "outputs": {"center": [.36, 0, -.016], "extent": [.22, .1, .05], "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
             observation(71, .0005)]
    episode(current, "r001", 101, calls=calls)
    episode(current, "r001", 102, calls=calls)
    episode(current, "r001", 103, calls=calls)
    pack = build_debug_evidence([old, current])
    primary = [row for row in pack["evidence"] if row["temporal_detail"]]
    assert [row["seed"] for row in primary] == [101, 103]
    for row in primary:
        assert [item["call_index"] for item in row["timeline"]] == [0, 35, 36, 49, 52, 71]
        assert row["timeline"][-1]["returned_public_state"]["robot0_gripper_qpos"] == [.0005, -.0005]
    assert "IMAGE_ARRAY_MUST_NOT_ENTER_TIMELINE" not in json.dumps(primary)
    _parts, receipts = image_content(pack["image_paths"], max_images=6)
    names = [Path(row["path"]).name for row in receipts]
    assert names == ["after.png", "after.png", "call-0050-close_gripper_arm0.png", "call-0050-close_gripper_arm0.png", "before.png", "before.png"]
    assert all(str(current) in row["path"] for row in receipts)
    assert len(json.dumps(pack, ensure_ascii=False, sort_keys=True)) <= 60000


def test_budget_discards_history_before_erasing_current_observations(tmp_path):
    old, current = tmp_path / "old", tmp_path / "current"
    for index in range(8):
        directory = episode(old, f"r{index}", 101)
        feedback = json.loads((directory / "public_feedback.json").read_text())
        feedback["error"] = {"type": "ValueError", "message": "different_" + chr(65 + index) + "x" * 500}
        write(directory / "public_feedback.json", feedback)
    episode(current, "r001", 101, calls=[observation(0, .018), observation(71, .0005)])
    full = build_debug_evidence([old, current])
    primary_only = build_debug_evidence([current])
    budget = primary_only["budget"]["serialized_chars"] + 600
    bounded = build_debug_evidence([old, current], max_chars=budget)
    assert bounded["coverage"]["historical_details_omitted_for_budget"] > 0
    assert bounded["evidence"][0]["timeline"] == full["evidence"][0]["timeline"]
    assert bounded["budget"]["primary_timelines_truncated"] is False


def test_early_stop_cannot_displace_same_perception_long_chain_or_its_middle_images(tmp_path):
    old, prior, current = tmp_path / "other_perception", tmp_path / "prior", tmp_path / "current"
    episode(old, "r001", 101, calls=[observation(index, .02) for index in range(20)])
    long_calls = [observation(index, .018 if index < 71 else .0005) for index in (0, 36, 49, 53, 71, 88)]
    for seed in (101, 102, 103):
        episode(prior, "r001", seed, calls=long_calls)
        episode(prior, "r004", seed, calls=[observation(0, .02), observation(16, .0005)])
        episode(current, "r001", seed, prefix="current", calls=[observation(0, .02), observation(16, .0005)])
    pack = build_debug_evidence([old, prior, current], temporal_campaign_roots=[prior, current])
    primary = [row for row in pack["evidence"] if row["temporal_detail"]]
    assert [(Path(row["campaign"]).name, row["revision_id"], row["seed"]) for row in primary] == [
        ("current", "r001", 101), ("current", "r001", 103), ("prior", "r001", 101), ("prior", "r001", 103)]
    assert all(any(call["call_index"] == 71 for call in row["timeline"]) for row in primary[2:])
    _parts, receipts = image_content(pack["image_paths"], max_images=6)
    assert [Path(row["path"]).name for row in receipts] == [
        "after.png", "after.png", "call-0050-close_gripper_arm0.png", "call-0050-close_gripper_arm0.png", "after.png", "after.png"]
    assert all(str(prior) in row["path"] and "r001" in row["path"] for row in receipts[2:])
    assert pack["coverage"]["explicit_temporal_campaign_roots"] == [str(prior), str(current)]


def test_recent_preserves_latest_and_previous_complete_versions_in_same_perception_scope(tmp_path):
    old, prior, current = tmp_path / "other_perception", tmp_path / "prior", tmp_path / "current"
    episode(old, "r099", 101, calls=[observation(i, .02) for i in range(30)])
    episode(prior, "r001", 101, calls=[observation(i, .02) for i in range(20)])
    for seed in (101, 102, 103):
        episode(prior, "r004", seed, calls=[observation(0, .02), observation(16, .0005)])
        episode(current, "r001", seed, prefix="current", calls=[observation(0, .02), observation(25, .0006)])
    incomplete = episode(current, "r002", 101, calls=[observation(0, .02)])
    write(incomplete / "result.json", {"native_success": None, "execution_complete": False})
    # A generated revision without a physical public result is not a predecessor.
    (current / "revisions/r003").mkdir(parents=True)
    pack = build_debug_evidence([old, prior, current], temporal_campaign_roots=[prior, current],
                                representative_mode="recent")
    primary = [row for row in pack["evidence"] if row["temporal_detail"]]
    assert [(Path(row["campaign"]).name, row["revision_id"], row["seed"]) for row in primary] == [
        ("current", "r001", 101), ("current", "r001", 103), ("prior", "r004", 101), ("prior", "r004", 103)]
    assert [row["selection_reasons"] for row in primary] == [
        ["latest_revision_first_seed"], ["latest_revision_last_seed"],
        ["previous_revision_first_seed"], ["previous_revision_last_seed"]]
    assert all(row["timeline"][-1]["call_index"] == 25 for row in primary[:2])
    assert all(row["timeline"][-1]["call_index"] == 16 for row in primary[2:])
    assert pack["coverage"]["rich_temporal_representatives"] == []
    assert pack["coverage"]["representative_mode"] == "recent"
    assert pack["coverage"]["primary_registration_checked"] is False
    _parts, receipts = image_content(pack["image_paths"], max_images=6)
    assert [Path(row["path"]).name for row in receipts] == [
        "after.png", "after.png", "call-0050-close_gripper_arm0.png", "call-0050-close_gripper_arm0.png", "after.png", "after.png"]
    assert all("r001" in row["path"] and str(current) in row["path"] for row in receipts[:2])
    assert all("r004" in row["path"] and str(prior) in row["path"] for row in receipts[2:])


def test_recent_with_one_complete_version_deduplicates_and_does_not_promote_incomplete(tmp_path):
    episode(tmp_path, "r001", 101, calls=[observation(0, .02)])
    incomplete = episode(tmp_path, "r002", 101)
    write(incomplete / "result.json", {"native_success": None, "execution_complete": False})
    pack = build_debug_evidence([tmp_path], representative_mode="recent")
    primary = [row for row in pack["evidence"] if row["temporal_detail"]]
    assert [(row["revision_id"], row["seed"]) for row in primary] == [("r001", 101)]
    assert pack["coverage"]["previous_temporal_representatives"] == []
    write(tmp_path / "revisions/r001/train/seed_101/result.json", {"execution_complete": False})
    pack = build_debug_evidence([tmp_path], representative_mode="recent")
    assert not any(row["temporal_detail"] for row in pack["evidence"])


def test_recent_budget_never_drops_previous_primary_observations_and_default_rich_is_unchanged(tmp_path):
    for revision in ("r001", "r002"):
        episode(tmp_path, revision, 101, calls=[observation(index, .02) for index in range(15)])
    assert build_debug_evidence([tmp_path]) == build_debug_evidence([tmp_path], representative_mode="rich")
    pack = build_debug_evidence([tmp_path], representative_mode="recent")
    assert all(len(row["timeline"]) == 15 for row in pack["evidence"] if row["temporal_detail"])
    with pytest.raises(ValueError, match="current public temporal evidence exceeds"):
        build_debug_evidence([tmp_path], representative_mode="recent", max_chars=4096)


def test_current_keeps_complete_latest_seed_extremes_and_historical_provenance(tmp_path):
    prior, current, excluded = tmp_path / "prior", tmp_path / "current", tmp_path / "excluded"
    episode(prior, "r001", 101, calls=[{"index": 0, "tool": "close_gripper_arm0", "ok": True},
                                      *[observation(i, .02) for i in range(1, 30)]])
    for seed in (101, 102, 103):
        episode(current, "r002", seed, calls=[observation(i, .018) for i in (0, 14, 36, 71)])
    incomplete = episode(current, "r003", 101)
    write(incomplete / "result.json", {"native_success": None, "execution_complete": False})
    episode(excluded, "r099", 101, calls=[observation(i, .02) for i in range(40)])
    pack = build_debug_evidence([prior, current, excluded], temporal_campaign_roots=[prior, current],
                                representative_mode="current")
    primary = [row for row in pack["evidence"] if row["temporal_detail"]]
    assert [(row["revision_id"], row["seed"]) for row in primary] == [("r002", 101), ("r002", 103)]
    assert all([call["call_index"] for call in row["timeline"]] == [0, 14, 36, 71] for row in primary)
    assert [row["selection_reasons"] for row in primary] == [
        ["latest_revision_first_seed"], ["latest_revision_last_seed"]]
    assert pack["coverage"]["previous_temporal_representatives"] == []
    assert pack["coverage"]["representative_mode"] == "current"
    assert pack["coverage"]["episodes_seen"] == 6
    assert any(row["campaign"] == str(prior) for row in pack["evidence"] if not row["temporal_detail"])
    assert all(str(current) in path and "r002" in path for path in pack["image_paths"])
    assert pack["budget"]["primary_timelines_truncated"] is False


def test_current_fails_instead_of_truncating_latest_timeline_and_ignores_incomplete(tmp_path):
    directory = episode(tmp_path, "r001", 101, calls=[observation(i, .02) for i in range(30)])
    with pytest.raises(ValueError, match="current public temporal evidence exceeds"):
        build_debug_evidence([tmp_path], representative_mode="current", max_chars=4096)
    write(directory / "result.json", {"native_success": None, "execution_complete": False})
    pack = build_debug_evidence([tmp_path], representative_mode="current")
    assert not any(row["temporal_detail"] for row in pack["evidence"])


@pytest.mark.parametrize("mode", ["", "latest", None, 1])
def test_unknown_representative_mode_is_rejected(tmp_path, mode):
    with pytest.raises(ValueError, match="representative_mode"):
        build_debug_evidence([tmp_path], representative_mode=mode)


@pytest.mark.parametrize("mode", ["rich", "recent", "current"])
def test_public_timeline_never_reads_hidden_or_heldout_files(tmp_path, monkeypatch, mode):
    directory = episode(tmp_path, "r001", 101, calls=[observation(0, .02)])
    write(directory / "host/trajectory.jsonl", {"secret": "FORBIDDEN"})
    write(tmp_path / "revisions/r001/selection/seed_126/public_feedback.json", {"secret": "FORBIDDEN"})
    write(tmp_path / "sealed_evaluation/seed_001/public_feedback.json", {"secret": "FORBIDDEN"})
    original = Path.read_bytes

    def guarded(path):
        assert not {"host", "selection", "sealed_evaluation"} & set(path.parts)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    pack = build_debug_evidence([tmp_path], representative_mode=mode)
    assert pack["coverage"]["episodes_seen"] == 1
    assert "FORBIDDEN" not in json.dumps(pack)


def test_real_public_training_regression_retains_initial_lift_and_transport_samples():
    root = Path(__file__).resolve().parents[2] / "runs/fede/aspire_handover_open_staged_20261023"
    feedback_path = root / "revisions/r001_ab902978fa56/train/seed_101/public_feedback.json"
    if not feedback_path.exists():
        pytest.skip("optional immutable local public training fixture is unavailable")
    # Direct pure summarization of the requested revision avoids selecting later revisions.
    from tools.fede.aspire_temporal_evidence import _timeline

    feedback = json.loads(feedback_path.read_text())
    timeline = {row["call_index"]: row for row in _timeline(feedback)}
    assert timeline[36]["returned_public_state"]["robot0_gripper_qpos"][0] == pytest.approx(.01824507625591582)
    assert timeline[49]["returned_public_state"]["robot0_gripper_qpos"][0] == pytest.approx(.018709571836184935)
    assert timeline[71]["returned_public_state"]["robot0_gripper_qpos"][0] == pytest.approx(.00048535400914981043, abs=5e-9)
    assert timeline[3]["returned_obb"]["center"][2] == pytest.approx(-.08435250148132482)
    assert timeline[52]["returned_obb"]["center"][2] == pytest.approx(-.01632008621232811)
    assert timeline[119]["returned_obb"]["center"][0] == pytest.approx(.4800162811065956)
    assert "close_gripper_arm0" not in timeline[71]["calls_since_previous_observation"]
    # Public joint observations make this immutable fixture 66,642 characters.
    # Keep every primary row; this diagnostic limit does not change the 60k default.
    pack = build_debug_evidence([root], max_chars=70000)
    rows = [row for row in pack["evidence"] if row["temporal_detail"] and row["revision_id"] == "r001_ab902978fa56"]
    assert [row["seed"] for row in rows] == [101, 103]
    assert all(71 in [call["call_index"] for call in row["timeline"]] for row in rows)
    _parts, receipts = image_content(pack["image_paths"], max_images=6)
    assert any("r001_ab902978fa56" in row["path"] and "call-" in row["path"] for row in receipts)
    assert pack["budget"]["serialized_chars"] <= 70000


def test_preceding_motion_targets_are_per_arm_bounded_inputs_and_reset_at_observation():
    from tools.fede.aspire_temporal_evidence import _timeline

    def ik(index, arm, z):
        return {"index": index, "tool": "solve_ik_" + arm, "ok": True,
                "inputs": {"args": [[.8, 0, z], [0, 1, 0, 0]], "kwargs": {}},
                "outputs": ["JOINT_OUTPUT_MUST_NOT_ENTER_TARGETS"] * 7}

    calls = [observation(10, .02), ik(11, "arm0", .2), ik(12, "arm1", .3),
             ik(13, "arm0", .25), ik(14, "arm0", .4), observation(15, .019),
             observation(16, .019), ik(17, "arm1", .5), observation(18, .018)]
    timeline = {row["call_index"]: row for row in _timeline({"calls": calls})}
    targets = timeline[15]["preceding_motion_targets"]
    assert targets["arm0"]["ik_call_count"] == 3
    assert targets["arm0"]["first"]["call_index"] == 11
    assert targets["arm0"]["last"]["position"] == [.8, 0, .4]
    assert targets["arm0"]["last"]["source_pointer"] == "/calls/4/inputs"
    assert targets["arm1"]["first"] == targets["arm1"]["last"]
    assert targets["arm1"]["first"]["quaternion"] == [0, 1, 0, 0]
    assert "JOINT_OUTPUT" not in json.dumps(targets)
    assert timeline[10]["preceding_motion_targets"] == {}
    assert timeline[16]["preceding_motion_targets"] == {}
    assert set(timeline[18]["preceding_motion_targets"]) == {"arm1"}


def test_pointing_timeline_retains_queries_pixels_and_invalid_results_without_image_inputs():
    from tools.fede.aspire_temporal_evidence import _timeline

    image_input = [[["POINTING_IMAGE_MUST_NOT_ENTER_TIMELINE"]]]
    calls = [observation(20, .02),
             {"index": 23, "tool": "point_prompt_molmo", "ok": True,
              "inputs": {"args": [image_input, "hammer handle center"], "kwargs": {}},
              "outputs": {"hammer handle center": [250, 290]}},
             {"index": 24, "tool": "point_prompt_molmo", "ok": True,
              "inputs": {"args": [], "kwargs": {"image": image_input, "text_prompt": "visible handle"}},
              "outputs": {"visible handle": [None, None]}},
             observation(26, .018),
             {"index": 29, "tool": "point_prompt_molmo", "ok": True,
              "inputs": {"args": [image_input], "kwargs": {"text_prompt": "handle tip"}},
              "outputs": None},
             {"index": 30, "tool": "point_prompt_molmo", "ok": True,
              "inputs": {"args": [image_input, "invalid pixel"], "kwargs": {}},
              "outputs": {"invalid pixel": [-10, 9999]}},
             {"index": 31, "tool": "point_prompt_molmo", "ok": False,
              "inputs": {"args": [image_input, {"not_a_string": "DO_NOT_COPY"}], "kwargs": {}},
              "error": {"type": "TypeError", "message": "invalid query"}}]
    rows = {row["call_index"]: row for row in _timeline({"calls": calls})}
    assert rows[23]["query"] == "hammer handle center"
    assert rows[23]["query_source_pointer"] == "/calls/1/inputs/args/1"
    assert rows[23]["returned_points"] == {"hammer handle center": [250, 290]}
    assert rows[24]["query"] == "visible handle"
    assert rows[24]["query_source_pointer"] == "/calls/2/inputs/kwargs/text_prompt"
    assert rows[24]["returned_points"] == {"visible handle": [None, None]}
    assert rows[24]["call_position"] == 2
    assert rows[24]["most_recent_observation_call_position"] == 0
    assert rows[29]["returned_points"] is None and rows[29]["output_recorded"] is True
    assert rows[29]["query"] == "handle tip"
    assert rows[29]["most_recent_observation_call_position"] == 3
    assert rows[30]["returned_points"] == {"invalid pixel": [-10, 9999]}
    assert rows[31]["query_unavailable"] is True
    assert rows[31]["output_recorded"] is False
    assert rows[31]["error"] == calls[-1]["error"]
    assert "POINTING_IMAGE_MUST_NOT_ENTER_TIMELINE" not in json.dumps(rows)
    assert "DO_NOT_COPY" not in json.dumps(rows)
    assert rows[23]["input_dataflow_verified"] is False
    assert "Model-estimated" in rows[23]["point_semantics"]


def test_deprojection_preserves_positional_keyword_and_mixed_scalars_without_array_inputs(tmp_path):
    matrix = [["CALIBRATION_OR_IMAGE_ARRAY_MUST_NOT_ENTER_TIMELINE"]]
    depth = 2.250157117843628
    point = [0.3550249646042473, 0.023805670063753892, -0.08061407106039575]
    calls = [observation(20, .02),
             {"index": 23, "tool": "pixel_to_world_point", "ok": True,
              "inputs": {"args": [131, 283, depth, matrix, matrix], "kwargs": {}}, "outputs": point},
             {"index": 24, "tool": "pixel_to_world_point", "ok": True,
              "inputs": {"args": [], "kwargs": {"u": 131, "v": 287, "z": depth,
                                                  "intrinsics": matrix, "extrinsics": matrix}}, "outputs": point},
             observation(26, .018),
             {"index": 29, "tool": "pixel_to_world_point", "ok": True,
              "inputs": {"args": [131], "kwargs": {"v": 287, "z": depth,
                                                     "intrinsics": matrix, "extrinsics": matrix}}, "outputs": point}]
    episode(tmp_path, "r001", 101, calls=calls)
    pack = build_debug_evidence([tmp_path])
    rows = {row["call_index"]: row for row in pack["evidence"][0]["timeline"]}
    assert rows[23]["input_scalars"] == {"u": 131, "v": 283, "z": depth}
    assert rows[23]["returned_point"] == point  # Retain the recorded precision, not 8-decimal rounding.
    assert rows[23]["source_pointer"] == "/calls/1"
    assert rows[23]["input_source_pointers"] == {
        "u": ["/calls/1/inputs/args/0"], "v": ["/calls/1/inputs/args/1"], "z": ["/calls/1/inputs/args/2"]}
    assert rows[24]["input_source_pointers"]["z"] == ["/calls/2/inputs/kwargs/z"]
    assert rows[29]["input_source_pointers"] == {
        "u": ["/calls/4/inputs/args/0"], "v": ["/calls/4/inputs/kwargs/v"], "z": ["/calls/4/inputs/kwargs/z"]}
    assert rows[23]["call_position"] == 1 and rows[23]["most_recent_observation_call_position"] == 0
    assert rows[29]["most_recent_observation_call_position"] == 3
    assert rows[23]["output_source_pointer"] == "/calls/1/outputs"
    assert rows[23]["output_recorded"] is True
    assert rows[23]["numeric_precision"] == "as_recorded_in_public_feedback"
    assert rows[23]["input_dataflow_verified"] is False
    assert "not native object pose" in rows[23]["result_semantics"]
    assert "sequence marker, not verified input provenance" in rows[23]["result_semantics"]
    assert "Exception: pixel_to_world_point" in pack["interpretation"]
    assert "CALIBRATION_OR_IMAGE_ARRAY" not in json.dumps(pack)


def test_deprojection_keeps_failure_null_invalid_and_missing_inputs_without_guessing():
    from tools.fede.aspire_temporal_evidence import _timeline

    wrong_array = [["WRONG_DEPTH_ARRAY_MUST_NOT_ENTER_TIMELINE"]]
    calls = [{"index": 5, "tool": "pixel_to_world_point", "ok": False,
              "inputs": {"args": [131, 283, wrong_array], "kwargs": {}},
              "error": {"type": "ValueError", "message": "expected scalar depth"}},
             {"index": 6, "tool": "pixel_to_world_point", "ok": True,
              "inputs": {"args": [-1, 9999, -2.0], "kwargs": {}}, "outputs": None},
             {"index": 7, "tool": "pixel_to_world_point", "ok": False,
              "inputs": {"args": [131, 283], "kwargs": {"u": 132}},
              "outputs": None, "error": {"type": "TypeError", "message": "duplicate u"}},
             {"index": 8, "tool": "pixel_to_world_point", "ok": True,
              "inputs": {"args": [131, 283, float("nan")], "kwargs": {}},
              "outputs": [float("nan"), None, "invalid coordinate"]},
             {"index": 9, "tool": "pixel_to_world_point", "ok": True,
              "inputs": None, "outputs": wrong_array}]
    rows = {row["call_index"]: row for row in _timeline({"calls": calls})}
    assert rows[5]["input_scalars"] == {"u": 131, "v": 283}
    assert rows[5]["unavailable_scalar_inputs"] == {"z": "not_numeric_scalar"}
    assert rows[5]["input_source_pointers"]["z"] == ["/calls/0/inputs/args/2"]
    assert rows[5]["output_recorded"] is False and rows[5]["returned_point"] is None
    assert rows[5]["error"] == calls[0]["error"]
    assert rows[5]["most_recent_observation_call_position"] == -1
    assert rows[6]["input_scalars"] == {"u": -1, "v": 9999, "z": -2.0}  # No clipping or invented validity.
    assert rows[6]["output_recorded"] is True and rows[6]["returned_point"] is None
    assert rows[7]["unavailable_scalar_inputs"] == {
        "u": "duplicate_positional_and_keyword_binding", "z": "missing_argument"}
    assert rows[7]["input_source_pointers"]["u"] == ["/calls/2/inputs/args/0", "/calls/2/inputs/kwargs/u"]
    assert rows[8]["input_scalars"]["z"] == {"nonfinite_number": "nan"}
    assert rows[8]["returned_point"] == [{"nonfinite_number": "nan"}, None, "invalid coordinate"]
    assert rows[9]["unavailable_scalar_inputs"] == dict.fromkeys(("u", "v", "z"), "missing_argument")
    assert rows[9]["non_point_output"]["type"] == "list"
    assert rows[9]["non_point_output"]["sha256"].startswith("sha256:")
    assert "returned_point" not in rows[9]
    assert "WRONG_DEPTH_ARRAY" not in json.dumps(rows, allow_nan=False)


def test_real_public_point_depth_and_world_result_are_no_longer_omitted():
    from tools.fede.aspire_temporal_evidence import _timeline

    path = Path(__file__).resolve().parents[2] / (
        "runs/fede/aspire_handover_public_hold_20261023/revisions/"
        "r001_681a1e3be1ed/train/seed_101/public_feedback.json")
    if not path.exists():
        pytest.skip("optional immutable local public training fixture is unavailable")
    feedback = json.loads(path.read_text())
    rows = {row["call_index"]: row for row in _timeline(feedback)}
    for index, preceding_observation in ((5, 2), (53, 50)):
        recorded = feedback["calls"][index]
        assert rows[index]["input_scalars"] == dict(zip(("u", "v", "z"), recorded["inputs"]["args"][:3]))
        assert rows[index]["returned_point"] == recorded["outputs"]
        assert rows[index]["most_recent_observation_call_position"] == preceding_observation
        assert rows[index]["input_dataflow_verified"] is False
    assert rows[5]["input_scalars"]["z"] == 2.250157117843628
    assert rows[53]["input_scalars"]["z"] == 2.2362208366394043
    assert rows[3]["returned_points"] == {"hammer handle": [131, 283]}
    assert rows[51]["returned_points"] == {"hammer handle": [131, 287]}


def test_real_height_correction_exposes_requested_target_before_fresh_observation():
    from tools.fede.aspire_temporal_evidence import _timeline

    path = Path(__file__).resolve().parents[2] / (
        "runs/fede/aspire_handover_open_codeaware_20261023/revisions/"
        "r003_420cba6a798c/train/seed_101/public_feedback.json")
    if not path.exists():
        pytest.skip("optional immutable local public training fixture is unavailable")
    feedback = json.loads(path.read_text())
    timeline = {row["call_index"]: row for row in _timeline(feedback)}
    for obs_index, first, last in ((109, 97, 107), (131, 119, 129), (153, 141, 151), (175, 163, 173)):
        target = timeline[obs_index]["preceding_motion_targets"]["arm0"]
        assert target["ik_call_count"] == 6
        assert target["first"]["call_index"] == first
        assert target["last"]["call_index"] == last
        for role, index in (("first", first), ("last", last)):
            raw = feedback["calls"][index]["inputs"]["args"]
            assert target[role]["position"] == [round(value, 8) for value in raw[0]]
            assert target[role]["quaternion"] == [round(value, 8) for value in raw[1]]
    assert timeline[131]["preceding_motion_targets"]["arm0"]["last"]["position"][2] == pytest.approx(.36614052)
    assert timeline[131]["returned_public_state"]["robot0_cartesian_pos"][2] == pytest.approx(.4775698)
