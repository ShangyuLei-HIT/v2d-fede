"""Capture must bind active native APIs, before any policy action starts."""
import copy
import json
from types import SimpleNamespace

import pytest

from fede.eal.adapters.base import canonical_hash
from fede.eal.tote_replay import native_episode_context
from fede.eal.backends.isaac_tote import IsaacToteBackend
from fede.eal.elevation_station import NativePoseVelocity
from tools.run_eal_scene_native import initialize_tote_evidence


def backend_double(robot):
    names = ["LiftJoint", "GuideFL", "GuideFR", "GuideRL", "GuideRR"]
    profile = {"schema": "fede.eal.environment_actuator_profile.v1", "station_id": "shelf_lift",
               "joint_order": names,
               "joints": {name: {"kind": "prismatic", "limits_m": [-1., 1.],
                                  "max_target_rate_m_s": .03, "max_force_n": 200.,
                                  "source_joint_path": "/World/Lift/" + name} for name in names}}
    backend = SimpleNamespace(
        stage_hash="0" * 64, profile={"id": robot, "usd_sha256": "1" * 64},
        manifest={"physics_hz": 1000 if robot == "g1_dex3" else 120,
                  "elevation_stations": {"shelf_lift": {"native_actuator_evidence_required": True}}},
        spec={"task_id": "tote_exchange"}, settle_steps=10, render=True, world=None,
        native_initializations=0, actions=[])

    def start(episode):
        assert backend.world is None
        backend.world = object()
        backend.episode = copy.deepcopy(episode)
        backend.native_initializations += 1
        backend.elevation_stations = {"shelf_lift": SimpleNamespace(
            native_actuator_profile=lambda: copy.deepcopy(profile),
            native_actuator_readback=lambda: pytest.fail("context must not submit/read step targets"))}
        if robot == "g1_dex3":
            backend.balance_controller = SimpleNamespace(settings=SimpleNamespace(hand_torque_fraction=.2))

    backend.start_episode = start
    return backend, profile


@pytest.mark.parametrize("robot", ["g1_dex3", "pal_tiago_dual"])
def test_worker_initializes_before_capturing_actual_five_dof_and_g1_profile(tmp_path, robot):
    backend, profile = backend_double(robot)
    # The actual context collector must reject the uninitialized constructor.
    with pytest.raises((ValueError, AttributeError)):
        native_episode_context(backend)
    episode = {"episode_id": "one_cold_episode", "work_order": {"target_count": 8}}
    live = initialize_tote_evidence(backend, episode, tmp_path)
    try:
        assert backend.native_initializations == 1 and backend.episode == episode
        assert backend.live_evidence is live and backend.actions == []
        context = json.loads((tmp_path / "live/index.json").read_text())["initialization_context"]
        assert context == native_episode_context(backend)
        assert context["environment_actuator_profiles"] == [profile]
        assert context["environment_actuator_profiles_sha256"] == canonical_hash([profile])
        assert context["environment_actuator_evidence_required"] is True
        assert ("g1_motor_limits_sha256" in context) == (robot == "g1_dex3")
    finally:
        live.close()


def test_startup_failure_creates_no_invented_context_or_live_observer(tmp_path):
    backend, _ = backend_double("pal_tiago_dual")

    def fail(episode):
        raise RuntimeError("native station could not initialize")

    backend.start_episode = fail
    with pytest.raises(RuntimeError, match="could not initialize"):
        initialize_tote_evidence(backend, {"episode_id": "failed"}, tmp_path)
    assert not (tmp_path / "live").exists()
    assert not hasattr(backend, "live_evidence")


@pytest.mark.parametrize("render", [False, True])
def test_sensor_assembly_precedes_settling_and_the_strict_encoder_anchor(render):
    backend = object.__new__(IsaacToteBackend)
    position = [0., 0., 0.]
    events = []
    backend.dt, backend.settle_steps, backend.render = .01, 25, render
    backend.elevation_base_encoder = NativePoseVelocity()
    backend.world = SimpleNamespace(current_time_step_index=2)
    backend.elevation_stations = {"shelf_lift": SimpleNamespace(step=lambda dt: events.append("motor"))}
    backend.base = SimpleNamespace(get_world_pose=lambda: (position[:], [1., 0., 0., 0.]))

    def assemble():
        # Boundary double for the measured SDK constructor resynchronization;
        # this is not a native simulation or a task trajectory.
        assert backend.world.current_time_step_index == 2
        assert not backend.elevation_base_encoder.history
        position[1] += .000001
        events.append("sensor_assembly")

    def step(**kwargs):
        assert kwargs == {"render": False}
        events.append("physics")
        backend.world.current_time_step_index += 1

    backend._initialize_camera = assemble
    backend._balance_step = lambda: events.append("balance")
    backend.world.step = step
    backend.render_frame = lambda: events.append("render")
    backend._settle_native_world()
    # No reset, tolerance or cached pose can mask another same-tick change.
    backend.elevation_base_encoder.update(backend.world.current_time_step_index * backend.dt, position)
    assert backend.world.current_time_step_index == 27
    assert events.count("physics") == backend.settle_steps
    assert events.count("sensor_assembly") == int(render)
    if render:
        assert events[0] == "sensor_assembly"
    position[1] += .000001
    with pytest.raises(ValueError, match="without a physical tick"):
        backend.elevation_base_encoder.update(backend.world.current_time_step_index * backend.dt, position)


def test_replay_context_binds_prephysics_stance_without_mutable_aliases():
    backend, _ = backend_double("g1_dex3")
    backend.start_episode({"episode_id": "initial_stance"})
    previous = native_episode_context(backend)
    assert "native_initial_joint_state" not in previous
    backend.native_initial_joint_state = {
        "schema": "logistics.native_initial_joint_state.v1", "status": "authored",
        "phase": "before_first_physics_step",
        "joints": {"hip": {"position_rad": -.1, "velocity_degrees_s": 0.}},
    }
    frozen = native_episode_context(backend)
    assert canonical_hash(previous) != canonical_hash(frozen)
    backend.native_initial_joint_state["joints"]["hip"]["position_rad"] = 0.
    assert frozen["native_initial_joint_state"]["joints"]["hip"]["position_rad"] == -.1
    assert canonical_hash(frozen) != canonical_hash(native_episode_context(backend))


def test_source_stance_initialization_failure_has_no_zero_stance_fallback(monkeypatch):
    from fede.eal.scenes.embodiments import BENCHMARK
    monkeypatch.syspath_prepend(str(BENCHMARK / "src"))
    from logistics_benchmark.runtime.backends import isaac_initial_state
    backend = object.__new__(IsaacToteBackend)
    backend.profile = {"id": "g1_dex3"}
    backend.manifest = {"robot": {"initial_joint_positions": {"hip": -.1}}}
    backend.stage = object()

    def reject(stage, manifest):
        assert stage is backend.stage
        assert manifest is backend.manifest["robot"]
        raise ValueError("invalid source stance")

    monkeypatch.setattr(isaac_initial_state, "author_initial_joint_state", reject)
    with pytest.raises(ValueError, match="invalid source stance"):
        backend._declare_prephysics_joint_state()
    assert not hasattr(backend, "native_initial_joint_state")


def test_sdk_reset_context_binds_inputs_while_actual_readback_remains_evidence():
    backend, _ = backend_double("g1_dex3")
    backend.start_episode({"episode_id": "sdk_reset"})
    backend.native_sdk_initial_joint_defaults = {
        "protocol": {"schema": "logistics.sdk_initial_joint_defaults.v1"},
        "native_dof_order": ["hip"], "source_positions_rad": [-.1],
        "default_velocities_rad_s": [0.], "default_efforts_nm": [0.],
        "actual_positions_rad": [-.10000000149], "actual_velocities_rad_s": [0.],
    }
    context = native_episode_context(backend)
    assert "actual_positions_rad" not in context["native_sdk_initial_joint_defaults"]
    backend.native_sdk_initial_joint_defaults["actual_positions_rad"][0] -= 1e-8
    assert native_episode_context(backend) == context
    backend.native_sdk_initial_joint_defaults["source_positions_rad"][0] = 0.
    assert canonical_hash(native_episode_context(backend)) != canonical_hash(context)
