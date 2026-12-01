import copy

import pytest

from fede.eal.adapters.fake import FakeAdapter
from fede.eal.replay import build_replay_report, replay_actions


def recorded_pair():
    adapter = FakeAdapter(seed=3)
    adapter.start_episode({"episode_id": "test_replay"})
    original = adapter.run_attempt({"attempt_id": "original"})
    replayed = adapter.replay({"attempt_id": "replayed", "actions": original["actions"]})
    return adapter, original, replayed


def test_empty_replay_never_establishes_determinism():
    report = build_replay_report({}, {})
    assert not report.passed
    assert report.determinism_tier is None
    assert report.status == "not_verified"


@pytest.mark.parametrize("field", ["observations", "actions", "state_digest", "status", "capability"])
def test_missing_execution_evidence_or_provenance_cannot_pass(field):
    _, original, replayed = recorded_pair()
    replayed.pop(field)
    if field == "state_digest":
        replayed.pop("final_state", None)
        replayed.pop("state", None)
        replayed.pop("physics_state_digest", None)
        replayed.pop("final_state_digest", None)
    assert not build_replay_report(original, replayed).passed


def test_native_claim_cannot_inherit_fake_t0():
    _, original, replayed = recorded_pair()
    for result in (original, replayed):
        result["capability"]["backend"] = "isaac_tote_exchange"
    report = build_replay_report(original, replayed, determinism_tier="T0_bitwise")
    assert not report.passed
    assert report.failure_reason == "backend_or_determinism_not_qualified"


def test_matching_final_digest_does_not_hide_intermediate_world_drift():
    _, original, replayed = recorded_pair()
    replayed["observations"][1]["world_fact"]["hidden_transient_difference"] = 1
    report = build_replay_report(original, replayed)
    assert not report.passed
    assert report.failure_reason == "world_state_trajectory_mismatch"


def test_duplicate_event_occurrence_does_not_disappear_in_set_comparison():
    _, original, replayed = recorded_pair()
    event = copy.deepcopy(replayed["events"][0])
    event["event_id"] += "_duplicate"
    replayed["events"].append(event)
    report = build_replay_report(original, replayed)
    assert not report.passed
    assert report.event_match_counts["fp"] == 1


def test_replay_helper_calls_restore_hook_not_a_new_attempt():
    adapter, original, _ = recorded_pair()

    class RestoreOnly:
        def hello(self):
            return adapter.hello()

        def run_attempt(self, request):
            raise AssertionError("Replay bypassed restore hook")

        def replay(self, request):
            return adapter.replay(request)

    assert replay_actions(RestoreOnly(), original).passed
