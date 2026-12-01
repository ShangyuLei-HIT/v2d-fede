"""CPU physical-boundary doubles; no test here certifies a native task."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_tote_policy_boundary import boundary_backend

from fede.eal.comparison import budget_for
from fede.eal.elevation_station import NativeElevationStation, ElevationNativeStateInvalid
from fede.eal.tote_native_journal import committed_commands
from fede.eal.tote_replay import _validated_native_commands, prepare_native_replay, native_episode_context
from fede.eal.validate import check_action_alignment


def _budgeted_backend(physics_hz=100):
    backend = boundary_backend()
    config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    budget = budget_for(config, "tote_exchange", 1, physics_hz)
    backend.episode["effective_budget"] = budget
    backend.dt = 1. / physics_hz
    backend.manifest = {"physics_hz": physics_hz, "variant": "base", "seed": 7}
    backend.simulator_version = "cpu_boundary_double"
    return backend


def test_invalid_policy_after_real_prefix_is_valid_failure_with_exact_budget_and_channels():
    backend = _budgeted_backend()
    calls = []
    def policy(actor, task):
        calls.append(actor)
        return {"hold_ticks": 1, "joint_positions": {"arm": .3}} if len(calls) == 1 else {"set_object_pose": {}}
    result = backend.run_attempt({"attempt_id": "reject", "agent_profile": "online_runtime", "policy": policy})
    assert result["status"] == "valid" and result["task_success"] is False
    assert result["policy_failure"]["kind"] == "invalid_policy_action"
    assert result["valid_for_metrics"] is True and result["native_execution"]["executed"] is True
    assert len(result["actions"]) == 1 and backend.world.tick == 1
    assert backend.position_targets == {"arm": .3}
    assert result["native_budget_enforcement"]["agent_profile"] == "online_runtime"
    assert result["native_budget_enforcement"]["used"]["native_commands"] == 1
    assert result["native_budget_enforcement"]["used"]["physics_ticks"] == 1
    assert result["native_budget_enforcement"]["unsettled_physics_ticks"] == 0
    assert result["policy_observation_channels"] == ["robot_observable"]
    assert result["condition_id"] == "downstream_online_runtime"
    check_action_alignment(result["actions"], observations=result["observations"], events=result["events"])


def test_invalid_precomputed_program_is_generation_failure_without_fake_actions():
    backend = _budgeted_backend()
    result = backend.run_attempt({"attempt_id": "invalid_program", "actions": [{"hold_ticks": 1}, {"set_object_pose": {}}]})
    assert result["status"] == "invalid_vacuous" and result["generation_failure"]["kind"] == "invalid_policy_action"
    assert result["actions"] == [] and backend.world.tick == 0 and backend.applied == []
    assert result["native_execution"]["executed"] is False
    assert result["native_budget_enforcement"]["used"]["native_commands"] == 0


def test_unknown_physics_is_infrastructure_even_with_an_invalid_program():
    backend = boundary_backend()
    original = backend._observation
    def invalid(*args):
        row = original(*args)
        row["world_fact"]["physics_valid"] = False
        return row
    backend._observation = invalid
    result = backend.run_attempt({"attempt_id": "invalid_sensor", "actions": [{"set_object_pose": {}}]})
    assert result["status"] == "infra_error" and not result.get("generation_failure")
    assert not result.get("policy_failure") and backend.applied == []


def _with_station(backend, *, height=.2, outside_after=None, journal_root=None):
    class World:
        tick = 0
        @property
        def current_time_step_index(self): return self.tick
        @property
        def current_time(self): return self.tick * backend.dt
        def step(self, *, render):
            self.tick += 1
            backend._step_contact_callbacks = 1
            backend._step_contact_reports = []
    backend.world = World()
    def position():
        return [2. if outside_after is not None and backend.world.tick >= outside_after else 0., 0., .8]
    backend.base = SimpleNamespace(get_world_pose=lambda: (np.array(position()), np.array([1., 0., 0., 0.])))
    backend.elevation_base_encoder = SimpleNamespace(update=lambda *args: {"ready": True, "velocity_xyz": [0., 0., 0.], "window_seconds": .2})
    backend.base_velocity_target = [0., 0., 0.]
    config = {"center_xyz": [0., 0., .04], "dimensions_xyz": [1.5, 1.5, .08], "dock_margin_m": .1,
              "deck_prim_path": "/World/Lift/Deck", "lower_m": 0., "upper_m": .65}
    station = SimpleNamespace(config=config, max_elevated_speed=.15, target=height, applied=height)
    station.state = lambda: {"valid": True, "source": "native_PhysX_rigid_pose_and_velocity",
        "position_m": height, "target_m": station.target, "docking_margin_m": .1,
        "max_elevated_base_speed_m_s": .15}
    station.check_motion = lambda pos, velocity: NativeElevationStation.check_motion(station, pos, velocity)
    station.request = lambda target, **kwargs: NativeElevationStation.request(station, target, **kwargs)
    station.step = lambda dt: None
    backend.elevation_stations = {"shelf_lift": station}
    backend._other_contacts = lambda path: [config["deck_prim_path"]]
    original = backend._observation
    def observation(*args):
        row = original(*args)
        row["robot_observable"]["odometry"] = {"position_xyz": position(), "pose_window_velocity_xyz": [0., 0., 0.]}
        row["world_fact"]["elevation_stations"] = {"shelf_lift": station.state()}
        row["schema"] = "fede.eal.observation.v1"
        world = row["world_fact"]
        world.update(robot_base_position=position(), robot_base_quaternion_xyzw=[0., 0., 0., 1.],
            joint_names=["wheel", "arm"], joint_positions=[0., 0.], joint_velocities=[0., 0.],
            controller_state=backend._native_drive_targets(), contact_pairs=[])
        for body in world["tote_exchange"]["products"].values():
            body.update(linear_velocity=[0., 0., 0.], angular_velocity=[0., 0., 0.])
        return row
    backend._observation = observation
    backend._native_drive_targets = lambda: {"position_targets": {"wheel": 0., "arm": backend.position_targets.get("arm", 0.)},
        "velocity_targets": {"wheel": backend.velocity_targets.get("wheel", 0.), "arm": 0.}}
    backend.tool_results = []
    if journal_root:
        backend.scene_contract = {}
        backend.live_evidence = SimpleNamespace(output=journal_root, action=lambda row: None)
    return station


def test_new_unsafe_machine_request_rejects_before_any_apply_and_refunds_reservation():
    backend = _budgeted_backend()
    station = _with_station(backend, height=0.)
    backend._other_contacts = lambda path: []
    result = backend.run_attempt({"attempt_id": "unsafe", "policy": lambda *a: {
        "hold_ticks": 6, "joint_positions": {"arm": .8}, "elevation_target_m": .2}})
    assert result["generation_failure"]["stage"] == "elevation_request"
    assert result["actions"] == [] and backend.applied == [] and backend.position_targets == {}
    assert backend.world.tick == 0 and station.target == 0.
    assert result["native_budget_enforcement"]["used"]["native_commands"] == 0
    assert result["native_budget_enforcement"]["unsettled_physics_ticks"] == 0


@pytest.mark.parametrize("physics_hz,planned,actual", [(100, 6, 2), (1000, 100, 5)])
def test_partial_hold_seals_only_actual_steps_with_bound_native_guard(tmp_path, physics_hz, planned, actual):
    backend = _budgeted_backend(physics_hz)
    _with_station(backend, outside_after=actual, journal_root=tmp_path)
    result = backend.run_attempt({"attempt_id": "partial", "policy": lambda *a: {"hold_ticks": planned}})
    assert result["status"] == "valid" and result["policy_failure"]["stage"] == "elevation_motion_guard"
    assert backend.world.tick == actual and len(result["actions"]) == 1
    action = result["actions"][0]
    assert action["requested"]["hold_ticks"] == action["clipped"]["hold_ticks"] == planned
    assert action["applied"]["hold_ticks"] == action["hold_ticks"] == actual
    assert result["native_budget_enforcement"]["used"]["physics_ticks"] == actual
    assert result["native_budget_enforcement"]["unsettled_physics_ticks"] == 0
    # A CPU fixture gets a complete initialization contract for strict replay tests;
    # the simulator identity remains explicit and cannot qualify a native trial.
    scene_contract = backend.scene_contract
    backend.scene_contract = None
    result["native_episode_context"] = native_episode_context(backend)
    backend.scene_contract = scene_contract
    commands = list(_validated_native_commands(result))
    assert len(commands) == 1 and len(commands[0]["steps"]) == actual
    assert commands[0]["commit"]["executed_hold_ticks"] == actual
    assert prepare_native_replay(result, backend.profile, allow_empty_source_suffix=True)[0][0]["hold_ticks"] == planned
    check_action_alignment(result["actions"], observations=result["observations"], events=result["events"])


def test_mid_hold_unknown_native_machine_state_retains_uncertain_tail(tmp_path):
    backend = _budgeted_backend()
    station = _with_station(backend, journal_root=tmp_path)
    original = station.check_motion
    def unknown(pos, velocity):
        if backend.world.tick == 2:
            raise ElevationNativeStateInvalid("unknown native pose")
        original(pos, velocity)
    station.check_motion = unknown
    with pytest.raises(ElevationNativeStateInvalid):
        backend.run_attempt({"attempt_id": "unknown", "policy": lambda *a: {"hold_ticks": 6}})
    backend.native_journal.close()
    assert backend.world.tick == 2 and backend.attempt_evidence["actions"] == []
    assert list(committed_commands(backend.native_journal.path))[-1]["committed"] is False
    assert backend.budget_guard.report()["unsettled_physics_ticks"] == 6


def test_repeated_acknowledged_target_allows_small_balance_correction():
    backend = _budgeted_backend()
    station = _with_station(backend)
    commands = iter([{"hold_ticks": 2, "elevation_target_m": .2, "joint_velocities": {"wheel": .04}}, None])
    result = backend.run_attempt({"attempt_id": "same_target", "policy": lambda *a: next(commands)})
    assert result["status"] == "valid" and len(result["actions"]) == 1
    assert not result.get("policy_failure") and backend.world.tick == 2 and station.target == .2


def test_engineering_diagnostic_rejection_never_counts_as_agent_generation_failure():
    backend = _budgeted_backend()
    result = backend.run_attempt({"attempt_id": "reference", "engineering_reference": True,
        "policy": lambda *a: {"set_object_pose": {}}})
    assert result["execution_role"] == "engineering_reference" and result["valid_for_metrics"] is False
    assert result["reference_rejection"]["attributable_to_agent"] is False
    assert not result.get("generation_failure") and not result.get("policy_failure")


def test_partial_hold_archives_original_commands_actual_steps_and_policy_failure(tmp_path):
    from tools.run_tote_exchange_eal import save_episode
    from fede.eal.comparison_campaign import load_native_execution
    backend = _budgeted_backend()
    _with_station(backend, outside_after=2, journal_root=tmp_path / "worker")
    result = backend.run_attempt({"attempt_id": "partial_seal", "policy": lambda *a: {"hold_ticks": 6}})
    backend.scene_contract = None
    backend.frames, backend.depth_frames = [], []
    backend.terminal = SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list)
    result["native_episode_context"] = native_episode_context(backend)
    output = tmp_path / "sealed"
    save_episode(output, backend, result, {**backend.profile, "id": "cpu_boundary_double"}, diagnostic=True)
    metadata_path = next(output.rglob("execution_result.json"))
    assert "observations" not in json.loads(metadata_path.read_text())
    loaded = load_native_execution("tote_exchange", metadata_path)
    assert loaded["actions"] == result["actions"] and loaded["observations"] == result["observations"]
    assert loaded["policy_failure"] == result["policy_failure"]
    assert len(list(_validated_native_commands(loaded))) == 1
    assert prepare_native_replay(loaded, backend.profile, allow_empty_source_suffix=True)[0] == [{"hold_ticks": 6}]
    assert json.loads(next(output.rglob("attempt.json")).read_text())["valid_for_metrics"] is False


@pytest.mark.parametrize("mutation", ["missing_stop", "wrong_actual", "zero_actual", "untyped", "no_violation", "unknown_state"])
def test_partial_journal_cannot_certify_arbitrary_truncation(tmp_path, mutation):
    backend = _budgeted_backend()
    _with_station(backend, outside_after=2, journal_root=tmp_path)
    result = backend.run_attempt({"attempt_id": "tamper", "policy": lambda *a: {"hold_ticks": 6}})
    rows = [json.loads(line) for line in Path(result["native_step_journal_path"]).read_text().splitlines()]
    commit = rows[-1]
    if mutation == "missing_stop": del commit["early_stop"]
    elif mutation == "wrong_actual": commit["executed_hold_ticks"] = 3
    elif mutation == "zero_actual": commit["executed_hold_ticks"] = 0
    elif mutation == "untyped": commit["early_stop"]["exception_type"] = "ValueError"
    elif mutation == "no_violation": commit["early_stop"]["robot_position_xyz"] = [0., 0., .8]
    elif mutation == "unknown_state": commit["early_stop"]["station_state"]["valid"] = False
    changed = tmp_path / "changed.jsonl"
    changed.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises((ValueError, KeyError)):
        list(committed_commands(changed))


def test_violation_on_final_requested_tick_remains_a_full_physical_failure(tmp_path):
    backend = _budgeted_backend()
    _with_station(backend, outside_after=2, journal_root=tmp_path)
    result = backend.run_attempt({"attempt_id": "last_tick",
        "policy": lambda *a: {"hold_ticks": 2}})
    assert result["policy_failure"]["native_guard"]["physics_tick"] == 2
    assert result["status"] == "valid" and result["task_success"] is False
    assert result["actions"][0]["hold_ticks"] == result["actions"][0]["clipped"]["hold_ticks"] == 2
    assert result["actions"][0]["applied"] == result["actions"][0]["clipped"]
    commit = list(committed_commands(result["native_step_journal_path"]))[0]["commit"]
    assert "executed_hold_ticks" not in commit and "early_stop" not in commit


def test_model_usage_survives_generated_invalid_action_failure():
    from fede.providers.base import GenerationRequest, GenerationResponse, Provider
    class ExactProvider(Provider):
        native_output_limit_enforced = True
        def generate(self, request):
            return GenerationResponse("bad generated action", usage={"input_tokens": 41, "output_tokens": 7},
                                      raw={"usage_is_exact": True})
    backend = _budgeted_backend()
    provider = ExactProvider()
    def policy(*args):
        provider.generate(GenerationRequest(messages=({"role": "user", "content": "task"},), max_output_tokens=100))
        return {"set_object_pose": {}}
    result = backend.run_attempt({"attempt_id": "model_failure", "policy": policy})
    used = result["native_budget_enforcement"]["used"]
    assert result["generation_failure"]["kind"] == "invalid_policy_action" and result["actions"] == []
    assert used["input_tokens"] == 41 and used["output_tokens"] == 7 and used["provider_calls"] == 1
    assert used["physics_ticks"] == used["native_commands"] == 0


def test_callback_exact_command_ceiling_is_recorded_without_an_extra_action_or_policy_call():
    backend = _budgeted_backend()
    backend.episode["effective_budget"]["native_commands"] = 2
    calls = []
    def policy(*args):
        calls.append(True)
        return {"hold_ticks": 1}
    result = backend.run_attempt({"attempt_id": "command_limit", "policy": policy})
    assert result["status"] == "valid" and result["task_success"] is False
    assert result["failure_class"] == "budget_exhausted" and "native_commands" in result["terminal_reason"]
    assert len(calls) == len(result["actions"]) == backend.world.tick == 2
    enforcement = result["native_budget_enforcement"]
    assert enforcement["used"]["native_commands"] == enforcement["used"]["physics_ticks"] == 2
    assert enforcement["unsettled_physics_ticks"] == 0 and enforcement["stops"][-1]["kind"] == "native_commands"
    assert result["valid_for_metrics"] is True and not result.get("generation_failure")


def test_complete_precomputed_program_at_ceiling_is_not_falsely_marked_budget_truncated():
    backend = _budgeted_backend()
    backend.episode["effective_budget"]["native_commands"] = 2
    result = backend.run_attempt({"attempt_id": "finite_program", "actions": [{"hold_ticks": 1}] * 2})
    assert result["status"] == "valid" and len(result["actions"]) == 2
    assert result.get("failure_class") is None and result["native_budget_enforcement"]["stops"] == []


@pytest.mark.parametrize("success", [False, True])
def test_command_ceiling_preserves_frozen_terminal_verdict(monkeypatch, success):
    import fede.eal.backends.isaac_tote as native
    original = native.ToteExchangeEvaluator
    class TerminalAtSecondBoundary(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.test_boundaries = 0
        def observe(self, observation):
            self.test_boundaries += 1
            return super().observe(observation)
        def result(self):
            row = super().result()
            if self.test_boundaries == 3:
                row.update(termination_recommended=True, task_success=success)
            return row
    monkeypatch.setattr(native, "ToteExchangeEvaluator", TerminalAtSecondBoundary)
    backend = _budgeted_backend()
    backend.episode["effective_budget"]["native_commands"] = 2
    result = backend.run_attempt({"attempt_id": "terminal_at_ceiling", "policy": lambda *a: {"hold_ticks": 1}})
    assert result["status"] == "valid" and result["task_success"] is success
    assert len(result["actions"]) == 2 and result.get("failure_class") is None
    assert result["native_budget_enforcement"]["stops"] == []
