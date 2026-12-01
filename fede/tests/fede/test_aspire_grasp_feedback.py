"""Bounded public grasp proposals and bimanual command/observation evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

from tools.fede.aspire_native_worker import summarize, summarize_grasp_result
from tools.fede.aspire_temporal_evidence import _timeline


def state(index, offset=0.0):
    return {"index": index, "tool": "get_observation", "ok": True, "outputs": {
        "robot0_joint_pos": [offset + i / 10 for i in range(7)],
        "robot1_joint_pos": [-offset - i / 10 for i in range(7)],
        "robot0_gripper_qpos": [.02, -.02], "robot1_gripper_qpos": [.04, -.04],
        "robot0_joint_vel": ["VELOCITY_NOT_REQUESTED"] * 7,
        "robot0_robotview": {"images": {"rgb": [["IMAGE_MUST_NOT_ENTER_TIMELINE"]]}}}}


def test_worker_top_five_scores_stay_paired_with_original_pose_indices_without_mutation():
    poses = np.repeat(np.eye(4)[None], 9, axis=0)
    poses[:, 0, 3] = np.arange(9)
    poses[5, 0, 0] = np.nan
    scores = np.array([.1, .8, .8, -.2, np.nan, .9, .3, .6, np.inf])
    original_poses, original_scores = poses.copy(), scores.copy()
    result = summarize_grasp_result((poses, scores))
    assert result["schema"] == "fede.aspire.public_grasp_candidates.v1"
    assert result["status"] == "ok"
    assert result["total_count"] == 9 and result["summarized_count"] == 5
    assert result["omitted_count"] == 4 and result["invalid_candidate_count"] == 3
    assert [candidate["index"] for candidate in result["candidates"]] == [5, 1, 2, 7, 6]
    assert [candidate["score"] for candidate in result["candidates"]] == [.9, .8, .8, .6, .3]
    assert [candidate["pose"][0][3] for candidate in result["candidates"]] == [5, 1, 2, 7, 6]
    assert result["candidates"][0]["pose"][0][0] == {"nonfinite_number": "nan"}
    assert result["candidates"][0]["finite_pose"] is False
    assert "nonfinite_scores_last" in result["selection"]
    json.dumps(result, allow_nan=False)
    np.testing.assert_equal(poses, original_poses)
    np.testing.assert_equal(scores, original_scores)
    # The general recorder remains shape-only for unrelated large arrays.
    assert summarize(poses) == {"shape": [9, 4, 4], "dtype": "float64"}


def test_worker_empty_and_nonfinite_score_results_are_explicit_json_safe():
    empty = summarize_grasp_result((np.empty((0, 4, 4)), np.empty(0)))
    assert empty["status"] == "empty"
    assert empty["total_count"] == empty["summarized_count"] == empty["omitted_count"] == 0
    result = summarize_grasp_result((np.repeat(np.eye(4)[None], 3, axis=0), np.array([np.nan, .1, np.inf])))
    assert [candidate["index"] for candidate in result["candidates"]] == [1, 0, 2]
    assert result["candidates"][1]["score"] == {"nonfinite_number": "nan"}
    assert result["candidates"][2]["score"] == {"nonfinite_number": "inf"}
    assert result["invalid_candidate_count"] == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("value", [None, (np.eye(4),), (np.eye(4), np.array([.8])),
                                     (np.zeros((2, 4, 4)), np.ones(1)),
                                     (np.full((1, 4, 4), "bad"), np.ones(1))])
def test_worker_malformed_results_do_not_invent_paired_candidates(value):
    result = summarize_grasp_result(value)
    assert result["status"] == "invalid_result" and result["candidates"] == []
    assert result["invalid_reason"]
    assert "total_count" not in result
    json.dumps(result, allow_nan=False)


def test_plan_grasp_timeline_preserves_paired_summary_and_input_provenance_without_arrays():
    poses = np.repeat(np.eye(4)[None], 7, axis=0)
    poses[:, 0, 3] = np.arange(7) / 1234567
    summary = summarize_grasp_result((poses, np.arange(7) / 10))
    calibration = [["CALIBRATION_ARRAY_MUST_NOT_ENTER_TIMELINE"] * 3 for _ in range(3)]
    calls = [state(20), {"index": 25, "tool": "plan_grasp", "ok": True,
             "inputs": {"args": [{"shape": [512, 512], "dtype": "float32"}, calibration,
                                  {"shape": [512, 512, 1], "dtype": "bool"}], "kwargs": {}},
             "outputs": summary}, state(30),
             {"index": 33, "tool": "plan_grasp", "ok": False,
              "inputs": {"args": [{"shape": [128, 128], "dtype": "float32"}],
                         "kwargs": {"intrinsics": calibration, "segmentation": [["MASK_ARRAY_MUST_NOT_ENTER"]]}},
              "error": {"type": "ConnectionError", "message": "planner unavailable"}}]
    rows = {row["call_index"]: row for row in _timeline({"calls": calls})}
    row = rows[25]
    assert row["returned_grasp_summary"]["candidates"] == summary["candidates"]
    assert row["returned_grasp_summary"]["total_count"] == 7
    assert row["input_summaries"]["depth"]["shape"] == [512, 512]
    assert row["input_summaries"]["intrinsics"]["shape_from_first_nested_branch"] == [3, 3]
    assert row["input_summaries"]["segmentation"]["dtype"] == "bool"
    assert row["input_summaries"]["depth"]["source_pointer"] == "/calls/1/inputs/args/0"
    assert row["output_source_pointer"] == "/calls/1/outputs"
    assert row["call_position"] == 1 and row["most_recent_observation_call_position"] == 0
    assert row["input_dataflow_verified"] is False
    assert "not measured object poses" in row["result_semantics"]
    assert rows[33]["input_summaries"]["intrinsics"]["source_pointer"] == "/calls/3/inputs/kwargs/intrinsics"
    assert rows[33]["most_recent_observation_call_position"] == 2
    assert rows[33]["output_recorded"] is False and rows[33]["error"] == calls[-1]["error"]
    text = json.dumps(rows, allow_nan=False)
    assert "CALIBRATION_ARRAY" not in text and "MASK_ARRAY_MUST" not in text and "IMAGE_MUST" not in text


def test_legacy_shape_only_grasp_results_and_duplicate_bindings_are_disclosed():
    calls = [{"index": 1, "tool": "plan_grasp", "ok": True,
              "inputs": {"args": [{"shape": [2, 2]}], "kwargs": {"depth": {"shape": [3, 3]}}},
              "outputs": [{"shape": [40, 4, 4], "dtype": "float64"}, {"shape": [40], "dtype": "float64"}]}]
    row = _timeline({"calls": calls})[0]
    assert row["returned_grasp_summary"]["candidate_summary_unavailable"] == "legacy_or_unrecognized_public_result"
    assert row["returned_grasp_summary"]["legacy_poses"]["shape"] == [40, 4, 4]
    assert "candidates" not in row["returned_grasp_summary"]
    assert row["input_summaries"]["depth"]["unavailable"] == "duplicate_positional_and_keyword_binding"
    assert row["input_summaries"]["segmentation"]["unavailable"] == "missing_argument"
    assert row["most_recent_observation_call_position"] == -1


def test_both_first_last_targets_have_exact_input_pointers_and_public_joint_observations():
    calls = [state(100)]
    for index in range(53):
        calls.append({"index": 101 + index, "tool": "move_to_joints_both", "ok": True,
                      "inputs": {"args": [[float(index)] * 7], "kwargs": {"joints1": [-.2] * 7}},
                      "outputs": None})
    calls.extend([state(200, .01), state(201, .01)])
    rows = {row["call_index"]: row for row in _timeline({"calls": calls})}
    group = rows[200]["preceding_motion_targets"]["both"]
    assert group["move_call_count"] == 53
    assert group["first"]["call_index"] == 101 and group["last"]["call_index"] == 153
    assert group["first"]["joint_targets"] == {"arm0": [0.] * 7, "arm1": [-.2] * 7}
    assert group["last"]["joint_targets"]["arm0"] == [52.] * 7
    assert group["last"]["input_source_pointers"]["joints0"]["source_pointer"] == "/calls/53/inputs/args/0"
    assert group["last"]["input_source_pointers"]["joints1"]["source_pointer"] == "/calls/53/inputs/kwargs/joints1"
    assert rows[200]["returned_public_state"]["robot0_joint_pos"] == [.01, .11, .21, .31, .41, .51, .61]
    assert rows[201]["preceding_motion_targets"] == {}
    assert len(rows) == 3  # The 53 motion calls are bounded by first/last, not copied individually.
    assert "VELOCITY_NOT_REQUESTED" not in json.dumps(rows)


def test_malformed_both_target_is_not_embedded_as_an_image_array():
    calls = [{"index": 1, "tool": "move_to_joints_both", "ok": False,
              "inputs": {"args": [[["BAD_JOINT_ARRAY"]] * 7, [.2] * 7]}}, state(2)]
    row = _timeline({"calls": calls})[-1]
    target = row["preceding_motion_targets"]["both"]["first"]
    assert target["unavailable_joint_targets"] == ["joints0"]
    assert target["joint_targets"] == {"arm1": [.2] * 7}
    assert target["ok"] is False and "BAD_JOINT_ARRAY" not in json.dumps(row)


def test_real_both_moves_are_recoverable_without_copying_every_command():
    path = Path(__file__).resolve().parents[2] / (
        "runs/fede/aspire_handover_verified_edits_20261023/revisions/"
        "r001_7d7b2447f77e/train/seed_101/public_feedback.json")
    if not path.exists():
        pytest.skip("optional immutable public fixture is unavailable")
    feedback = json.loads(path.read_text())
    rows = _timeline(feedback)
    groups = [row["preceding_motion_targets"]["both"] for row in rows
              if "both" in row.get("preceding_motion_targets", {})]
    assert len(groups) == 9 and sum(group["move_call_count"] for group in groups) == 53
    for group in groups:
        for which in ("first", "last"):
            item = group[which]
            raw = feedback["calls"][item["call_index"]]["inputs"]["args"]
            assert item["joint_targets"] == {
                f"arm{arm}": [round(value, 8) for value in raw[arm]] for arm in (0, 1)}
    observation212 = next(row for row in rows if row["call_index"] == 212)
    assert len(observation212["returned_public_state"]["robot0_joint_pos"]) == 7
    assert observation212["preceding_motion_targets"]["both"]["last"]["call_index"] == 211
