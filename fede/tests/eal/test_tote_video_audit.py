"""Coverage checks must reject a convincing but incomplete presentation cut."""
import copy

from tools.audit_tote_native_video import timing_checks, video_layout_checks


def fixture():
    observations = [{"sample_id": f"s{i}", "physics_tick": 600 + i * 6, "sim_time": 5. + i / 20}
                    for i in range(3)]
    timestamps = {"capture": "native_overview_and_ego", "timing": "actual_physics_time",
        "encoder_exit_code": 0, "fps": 20, "frames": 3,
        "samples": [{**row, "video_frames_appended": 1} for row in observations]}
    stream = {"avg_frame_rate": "20/1", "nb_frames": "3", "duration": ".15"}
    return observations, timestamps, stream


def test_complete_native_time_coverage():
    assert all(timing_checks(*fixture()).values())


def test_missing_initial_coverage_cannot_pass_despite_matching_video_duration():
    observations, timestamps, stream = fixture()
    timestamps["samples"] = timestamps["samples"][1:]
    checks = timing_checks(observations, timestamps, stream)
    assert not checks["all_eal_samples_captured"]
    assert not checks["frame_appends_match_encoded_stream"]


def test_duplicated_sample_ids_and_fake_extra_frames_do_not_establish_coverage():
    observations, timestamps, stream = fixture()
    timestamps["samples"][1] = copy.deepcopy(timestamps["samples"][0])
    assert not timing_checks(observations, timestamps, stream)["all_eal_samples_captured"]
    timestamps["samples"][0]["video_frames_appended"] = True
    assert not timing_checks(observations, timestamps, stream)["frame_appends_match_encoded_stream"]


def test_repeating_a_later_frame_across_missing_native_samples_is_not_complete_video():
    observations, timestamps, stream = fixture()
    observations[1]["sim_time"], observations[2]["sim_time"] = 5.5, 5.55
    timestamps["samples"] = [{**row, "video_frames_appended": appended}
        for row, appended in zip(observations, [1, 10, 1])]
    timestamps["frames"] = 12
    stream.update(nb_frames="12", duration=".6")
    checks = timing_checks(observations, timestamps, stream)
    assert checks["complete_physics_duration"]
    assert checks["frame_appends_match_encoded_stream"]
    assert not checks["native_samples_cover_each_video_frame_period"]


def test_follow_layout_requires_three_native_panels_and_preserves_legacy_two_panel_layout():
    legacy, panels = video_layout_checks({}, {"width": 1920, "height": 720})
    assert all(legacy.values()) and set(panels) == {"overview", "ego"}
    follow = {"additional_native_follow": True, "canvas_size": [1920, 1080],
        "panels": {"overview": [0, 0, 1280, 720], "ego": [1280, 480, 640, 480],
            "follow": [1280, 0, 640, 480]}}
    checks, panels = video_layout_checks(follow, {"width": 1920, "height": 1080})
    assert all(checks.values()) and set(panels) == {"overview", "ego", "follow"}
    follow["panels"]["ego"] = [1280, 120, 640, 480]
    assert not video_layout_checks(follow, {"width": 1920, "height": 1080})[0]["native_panel_layout"]
    follow["panels"]["ego"] = [1280, 900, 640, 480]
    assert not video_layout_checks(follow, {"width": 1920, "height": 1080})[0]["native_panel_layout"]
