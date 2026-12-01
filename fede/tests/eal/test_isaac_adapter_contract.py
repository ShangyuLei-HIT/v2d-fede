"""Guard against capability receipts that promise unimplemented native hooks."""
import json
import subprocess

import pytest

from fede.eal.adapters.base import AdapterError
from fede.eal.adapters.isaac_logistics import IsaacLogisticsAdapter
from fede.eal.adapters.base import NativeAction, ObservationSample
from fede.eal.detectors import make_event
from fede.eal.validate import ValidationError


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(IsaacLogisticsAdapter, "_probe", staticmethod(
        lambda executable: {"missing": [], "imports": {"isaacsim": True, "pxr": True}}))


def test_arbitrary_backend_does_not_advertise_native_hooks(installed):
    adapter = IsaacLogisticsAdapter(backend=object())
    assert adapter.hello()["status"] == "native_validation_pending"
    assert adapter.hello()["capabilities"]["native_action_apply_hook"] == "pending"
    assert adapter.run_attempt({})["failure_class"] == "native_action_hook_pending"


class Worker:
    def __init__(self):
        self.calls = []

    def hello(self):
        return {"backend": "isaac_tote_exchange", "status": "available"}

    def start_episode(self, spec):
        self.calls.append(("start", spec))
        return {"status": "available"}

    def run_attempt(self, request):
        self.calls.append(("run", request))
        return {"status": "infra_error", "reason": "controlled_worker_error"}

    def replay(self, request):
        self.calls.append(("replay", request))
        return {"status": "unavailable", "reason": "replay_not_qualified"}

    def close_episode(self):
        self.calls.append(("close", {}))
        return {"status": "closed"}


def test_valid_hooks_are_called_and_replay_never_falls_back_to_run(installed):
    worker = Worker()
    adapter = IsaacLogisticsAdapter(backend=worker)
    assert adapter.hello()["status"] == "available"
    assert adapter.hello()["capabilities"]["determinism_tier"] == "unknown"
    with pytest.raises(AdapterError, match="start_episode"):
        adapter.run_attempt({})
    adapter.start_episode({"episode_id": "ep"})
    assert adapter.run_attempt({"attempt_id": "a"})["status"] == "infra_error"
    assert adapter.replay({})["status"] == "unavailable"
    adapter.close_episode()
    assert [x[0] for x in worker.calls] == ["start", "run", "replay", "close"]


def test_success_without_native_action_evidence_is_rejected(installed):
    worker = Worker()
    worker.run_attempt = lambda request: {"status": "valid", "outcome": "first_success"}
    adapter = IsaacLogisticsAdapter(backend=worker)
    adapter.start_episode({"episode_id": "ep"})
    with pytest.raises(AdapterError, match="evidence"):
        adapter.run_attempt({})


def test_probe_program_prints_once_even_when_all_modules_exist(monkeypatch):
    def run(args, **kwargs):
        program = args[-1]
        scope = {}
        # Execute the actual probe with deterministic import and metadata APIs.
        monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
        monkeypatch.setattr("importlib.metadata.version", lambda name: "6.1.0")
        import contextlib
        import io
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(program, scope)
        assert len(output.getvalue().splitlines()) == 1
        return subprocess.CompletedProcess(args, 0, output.getvalue(), "")
    monkeypatch.setattr(subprocess, "run", run)
    result = IsaacLogisticsAdapter._probe("selected-python")
    assert result["missing"] == []
    assert result["imports"]["isaacsim_version"] == "6.1.0"


def native_result():
    observations = [ObservationSample(
        sample_id=f"sample_{tick}", attempt_id="attempt", branch_epoch=0,
        local_tick=tick, physics_tick=tick, sim_time=tick / 50,
        world_fact={"physics_valid": True}, robot_observable={"proprio": {"joint_position": [0.0]}},
        availability={"world_fact": True, "robot_observable": True},
    ).to_dict() for tick in range(2)]
    action = NativeAction(action_index=0, attempt_id="attempt", branch_epoch=0,
                          local_tick=0, physics_tick=0, pre_sample_id="sample_0", post_sample_id="sample_1",
                          requested={"joint_target": [0.1]}, clipped={"joint_target": [0.1]},
                          applied={"joint_target": [0.1]}).to_dict()
    return {"status": "valid", "attempt_id": "attempt", "task_success": False,
            "observations": observations, "actions": [action], "events": []}


def test_complete_native_boundary_contract_is_accepted():
    result = native_result()
    assert IsaacLogisticsAdapter._validate_result(result) == result


@pytest.mark.parametrize("fault", [
    "success_on_infra_result", "outcome_on_invalid_result", "privacy_channel_override",
    "backwards_sim_time", "negative_clock", "missing_world_availability", "empty_world_state",
    "partial_fidelity", "foreign_event_attempt", "foreign_event_branch", "duplicate_events",
    "dangling_reference_string",
])
def test_native_receipts_reject_missing_evidence_and_cross_boundary_claims(fault):
    result = native_result()
    if fault == "success_on_infra_result":
        result = {"status": "infra_error", "task_success": True}
    elif fault == "outcome_on_invalid_result":
        result = {"status": "invalid_setup", "outcome": "first_success"}
    elif fault == "privacy_channel_override":
        result["observations"][0]["robot_observable"] = {"channel": "world_fact", "world_fact": {"answer": 1}}
    elif fault == "backwards_sim_time":
        result["observations"][1]["sim_time"] = 0
    elif fault == "negative_clock":
        result["observations"][0]["sim_time"] = -1
    elif fault == "missing_world_availability":
        result["observations"][0]["availability"] = {"world_fact": False}
    elif fault == "empty_world_state":
        result["observations"][0]["world_fact"] = {}
    elif fault == "partial_fidelity":
        result["observations"][0]["source_fidelity"] = "partial"
    elif fault == "dangling_reference_string":
        result["actions"][0]["world_fact_ref"] = {"ref": "observations.jsonl#unknown/world_fact"}
    else:
        event = make_event(attempt_id="foreign" if fault == "foreign_event_attempt" else "attempt",
                           kind="drop", start_tick=0, branch_epoch=1 if fault == "foreign_event_branch" else 0).to_dict()
        result["events"] = [event, event.copy()] if fault == "duplicate_events" else [event]
        result["actions"][0]["event_ids"] = [event["event_id"]]
    with pytest.raises((AdapterError, ValidationError, ValueError)):
        IsaacLogisticsAdapter._validate_result(result)


def test_worker_response_must_match_the_requested_attempt(installed):
    worker = Worker()
    worker.run_attempt = lambda request: native_result()
    adapter = IsaacLogisticsAdapter(backend=worker)
    adapter.start_episode({"episode_id": "ep"})
    with pytest.raises((AdapterError, ValidationError), match="attempt"):
        adapter.run_attempt({"attempt_id": "another_attempt"})


def test_failed_restart_cannot_reuse_previous_episode(installed):
    worker = Worker()
    adapter = IsaacLogisticsAdapter(backend=worker)
    adapter.start_episode({"episode_id": "ep_1"})
    worker.start_episode = lambda spec: {"status": "invalid_setup"}
    adapter.start_episode({"episode_id": "ep_2"})
    with pytest.raises(AdapterError, match="start_episode"):
        adapter.run_attempt({"attempt_id": "attempt_2"})
