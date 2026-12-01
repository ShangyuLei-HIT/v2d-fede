from __future__ import annotations

from fede.eal.detectors import DetectorConfig, EventDetector


def test_offline_detector_debounces_identical_failure_events_deterministically():
    detector = EventDetector(DetectorConfig(table_z=0.0, debounce_gap=1))
    samples = [
        {"object_pos": [0.0, 0.0, -0.1]},
        {"object_pos": [0.0, 0.0, -0.2]},
        {"object_pos": [0.0, 0.0, 1.0]},
    ]
    first = detector.detect_sequence(samples, attempt_id="attempt")
    second = detector.detect_sequence(samples, attempt_id="attempt")
    assert [(event.kind, event.start_tick, event.end_tick, event.event_id) for event in first] == [
        ("drop", 0, 2, first[0].event_id),
    ]
    assert first == second
