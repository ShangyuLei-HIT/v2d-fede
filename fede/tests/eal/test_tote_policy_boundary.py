"""CPU control-boundary tests; the test doubles are not native task evidence."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_tote_exchange import fixture
from test_tote_native_commands import PROFILE

from fede.eal.backends.isaac_tote import IsaacToteBackend


def boundary_backend():
    spec, rows = fixture()
    backend = object.__new__(IsaacToteBackend)
    backend.profile = {**PROFILE, "usd_sha256": "0" * 64}
    backend.stage_hash, backend.settle_steps = "0" * 64, 0
    backend.spec = spec
    backend.episode = {"episode_id": "cpu_boundary_test"}
    backend.position_targets = {}
    backend.velocity_targets = {}
    backend.dt, backend.render = 0.01, False
    backend.world = SimpleNamespace(tick=0)
    backend.applied = []

    def step(*, render):
        backend.world.tick += 1

    def observation(attempt, epoch, tick):
        row = copy.deepcopy(rows[0])
        row.update(sample_id=f"{attempt}_{tick}", attempt_id=attempt, branch_epoch=epoch,
                   local_tick=tick, physics_tick=backend.world.tick, sim_time=backend.world.tick * backend.dt)
        row["world_fact"]["private_test_marker"] = "must_not_reach_policy"
        row["robot_observable"] = {"joint_positions": [0.0], "terminal_results": []}
        return row

    backend.world.step = step
    backend._observation = observation
    backend._apply_targets = lambda: backend.applied.append(copy.deepcopy(backend.position_targets))
    return backend


def test_compiled_geometry_locator_is_available_only_in_the_offline_channel(tmp_path):
    import hashlib

    backend = boundary_backend()
    backend.scene = backend.scene_package = tmp_path
    backend.stage_path = tmp_path / "scene.usda"
    backend.stage_path.write_text("#usda 1.0\n")
    backend.stage_hash = hashlib.sha256(backend.stage_path.read_bytes()).hexdigest()
    sample = backend._observation("geometry", 0, 0)
    delivered = backend.data_engine_observation(sample)
    locator = delivered["scene"]["compiled_stage"]
    assert locator["path"] == str(backend.stage_path)
    assert locator["sha256"] == "sha256:" + backend.stage_hash
    assert locator["package_root"] == str(tmp_path)
    assert locator["access"] == "read_only_authored_geometry"
    assert "compiled_stage" not in repr(backend.actor_policy_observation(sample))
    locator["sha256"] = "modified_copy"
    assert backend.data_engine_observation(sample)["scene"]["compiled_stage"]["sha256"] == "sha256:" + backend.stage_hash


def test_authored_workcell_access_is_offline_only_without_reference_role(tmp_path):
    backend = boundary_backend()
    backend.scene = tmp_path
    backend.manifest = {"variant": "cpu_workcell", "seed": 321, "physics_hz": 1000,
        "bins": [{"id": "loaded_tote", "position_xyz": [1., 2., 3.],
            "rotation_xyzw": [0., 0., 0., 1.], "half_extents_xyz": [.1, .2, .3]}]}
    (tmp_path / "navigation.json").write_text(json.dumps({"bounds_xy": [[-2, -2], [2, 2]], "obstacles": []}))
    sample = backend._observation("offline_geometry", 0, 0)
    public = backend._public_task(include_workcell=False)
    assert set(public) == {"task_id", "goal"}
    offline = backend.data_engine_observation(sample)
    disclosed = offline["scene"]["authored_workcell_task"]
    assert disclosed["task_id"] == public["task_id"]
    assert disclosed["goal"] == public["goal"]
    assert disclosed["workcell"]["physics_hz"] == 1000
    assert disclosed["workcell"]["nominal_totes"][0]["id"] == "loaded_tote"
    assert "authored_workcell_task" not in backend.actor_policy_observation(sample)
    # Both online and ASPIRE consume the unchanged robot projection and normal
    # task API. Disclosing metadata did not request reference execution.
    assert backend._public_task(include_workcell=False) == public
    disclosed["goal"]["old_bin_id"] = "mutated"
    disclosed["workcell"]["nominal_totes"][0]["position_xyz"][0] = 999
    again = backend.data_engine_observation(sample)["scene"]["authored_workcell_task"]
    assert again["goal"] == public["goal"]
    assert again["workcell"]["nominal_totes"][0]["position_xyz"][0] == 1.


def test_missing_fixture_map_is_explicitly_unavailable():
    backend = boundary_backend()
    disclosed = backend.data_engine_observation(backend._observation("fixture", 0, 0))["scene"]["authored_workcell_task"]
    assert disclosed["available"] is False
    assert "manifest.physics_hz" in disclosed["missing_fields"]
    assert "scene" in disclosed["missing_fields"]


def test_cached_authored_metadata_remains_detached_between_policy_reads(tmp_path):
    backend = boundary_backend()
    backend.manifest = {"nested": {"inventory": [{"id": "original"}]}}
    backend.scene_contract = {"dependencies": {"asset": {"sha256": "frozen"}}}
    sample = backend._observation("immutable_authored", 0, 0)
    first = backend.data_engine_observation(sample)
    first["scene"]["manifest"]["nested"]["inventory"][0]["id"] = "forged"
    first["scene"]["scene_contract"]["dependencies"]["asset"]["sha256"] = "forged"
    second = backend.data_engine_observation(sample)
    assert second["scene"]["manifest"] == backend.manifest
    assert second["scene"]["scene_contract"] == backend.scene_contract
    assert second["scene"]["manifest"] is not backend.manifest


def test_policy_only_receives_copied_actor_observation_and_public_job_goal():
    backend = boundary_backend()
    inputs = []

    def policy(actor, public_task):
        inputs.append((copy.deepcopy(actor), copy.deepcopy(public_task)))
        assert set(actor) == {"joint_positions", "terminal_results"}
        assert set(public_task) == {"task_id", "goal"}
        assert "must_not_reach_policy" not in repr((actor, public_task))
        assert "regions" not in public_task and "bin_geometry" not in public_task
        actor["joint_positions"][0] = 999
        public_task["goal"]["old_bin_id"] = "wrong_tote"
        return {"hold_ticks": 6}

    result = backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test", "policy": policy, "max_actions": 2})
    assert len(inputs) == 2
    assert all(row["robot_observable"]["joint_positions"] == [0.0] for row in result["observations"])
    assert backend.spec["goal"]["old_bin_id"] == "loaded_tote"
    assert result["task_success"] is False


def test_default_offline_policy_receives_both_detached_channels_and_authored_context():
    backend = boundary_backend()
    backend.manifest = {"variant": "base", "authored_fixture": {"height": 0.8}}
    received = []

    def policy(observation, task):
        received.append(copy.deepcopy(observation))
        assert observation["agent_profile"] == "offline_data_engine"
        assert observation["world_fact"]["private_test_marker"] == "must_not_reach_policy"
        assert observation["robot_observable"]["joint_positions"] == [0.0]
        assert observation["task"]["goal"]["old_bin_id"] == "loaded_tote"
        assert observation["scene"]["manifest"]["authored_fixture"]["height"] == 0.8
        assert observation["controller_geometry"]["robot_profile"]["usd_sha256"] == "0" * 64
        observation["world_fact"]["private_test_marker"] = "mutated"
        observation["robot_observable"]["joint_positions"][0] = 999
        observation["task"]["goal"]["old_bin_id"] = "mutated"
        observation["scene"]["manifest"]["authored_fixture"]["height"] = 999
        observation["controller_geometry"]["position_targets"]["arm"] = 999
        return {"hold_ticks": 1}

    result = backend.run_attempt({"attempt_id": "offline", "policy": policy, "max_actions": 1})
    assert result["agent_profile"] == "offline_data_engine"
    assert result["condition_id"] == "fede_offline_data_engine"
    assert result["information_contract"]["world_fact_read"] is True
    assert result["policy_observation_channels"] == ["world_fact", "robot_observable"]
    assert len(received) == 1
    assert backend.manifest["authored_fixture"]["height"] == 0.8
    assert backend.spec["goal"]["old_bin_id"] == "loaded_tote"
    assert backend.position_targets == {}
    for sample in result["observations"]:
        assert sample["world_fact"]["private_test_marker"] == "must_not_reach_policy"
        assert sample["robot_observable"]["joint_positions"] == [0.0]
        assert "world_fact" not in sample["robot_observable"]


def test_offline_native_rgb_and_depth_are_still_copies_inside_robot_channel():
    backend = boundary_backend()
    backend.frames, backend.depth_frames = [], []
    original = backend._observation

    def observation(attempt, epoch, tick):
        sample = original(attempt, epoch, tick)
        ref = f"media/{sample['sample_id']}"
        sample["robot_observable"].update(ego_image={"ref": ref + ".png"}, ego_depth={"ref": ref + ".npy"})
        backend.frames.append((ref + ".png", np.full((2, 3, 3), 27, dtype=np.uint8)))
        backend.depth_frames.append((ref + ".npy", np.full((2, 3), .8, dtype=np.float32)))
        return sample

    def policy(value, task):
        robot = value["robot_observable"]
        assert value["world_fact"]["private_test_marker"] == "must_not_reach_policy"
        assert robot["ego_rgb"].shape == (2, 3, 3)
        assert robot["ego_depth_m"].shape == (2, 3)
        robot["ego_rgb"][:] = 255
        robot["ego_depth_m"][:] = 99
        return {"hold_ticks": 1}

    backend._observation = observation
    result = backend.run_attempt({"attempt_id": "offline_rgbd", "policy": policy, "max_actions": 1})
    assert all(np.all(pixels == 27) for _, pixels in backend.frames)
    assert all(np.all(pixels == np.float32(.8)) for _, pixels in backend.depth_frames)
    assert all("ego_rgb" not in row["robot_observable"] for row in result["observations"])


def test_reference_profile_keeps_flat_robot_input_and_is_recorded_separately():
    backend = boundary_backend()

    def policy(actor, task):
        assert set(actor) == {"joint_positions", "terminal_results"}
        assert "world_fact" not in actor
        return {"hold_ticks": 1}

    result = backend.run_attempt({"attempt_id": "aspire", "agent_profile": "aspire_reference",
                                  "policy": policy, "max_actions": 1})
    assert result["agent_profile"] == "aspire_reference"
    assert result["condition_id"] == "aspire_pinned_upstream"
    assert result["policy_observation_channels"] == ["robot_observable"]


def test_unknown_observation_profile_is_rejected_before_any_native_action():
    backend = boundary_backend()
    with pytest.raises(ValueError, match="profile"):
        backend.run_attempt({"attempt_id": "invalid", "agent_profile": "all_access",
                             "actions": [{"hold_ticks": 1}]})
    assert backend.world.tick == 0 and not backend.applied


def test_wrapped_policy_profile_mismatch_is_rejected_before_physics():
    from fede.eal.cap_bridge import wrap_policy

    backend = boundary_backend()
    policy = wrap_policy(lambda actor, task: {"hold_ticks": 1}, "tote_exchange", agent_profile="online_runtime")
    with pytest.raises(ValueError, match="different information profiles"):
        backend.run_attempt({"attempt_id": "mismatch", "policy": policy, "max_actions": 1})
    assert backend.world.tick == 0 and not backend.applied


def test_policy_cannot_mutate_previously_recorded_requested_commands_by_reusing_a_dict():
    backend = boundary_backend()
    reused = {"hold_ticks": 6, "joint_positions": {"arm": 0.25}}
    calls = 0

    def policy(actor, public_task):
        nonlocal calls
        calls += 1
        reused["joint_positions"]["arm"] = calls * 0.25
        return reused

    result = backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test", "policy": policy, "max_actions": 2})
    assert [row["requested"]["joint_positions"]["arm"] for row in result["actions"]] == [0.25, 0.5]
    reused["joint_positions"]["arm"] = -999
    assert result["actions"][1]["requested"]["joint_positions"]["arm"] == 0.5


def test_policy_gets_native_rgb_copy_without_mutating_frames_or_persistent_observations():
    backend = boundary_backend()
    backend.frames = []
    original_observation = backend._observation

    def observation(attempt, epoch, tick):
        row = original_observation(attempt, epoch, tick)
        ref = f"media/ego/{row['sample_id']}.png"
        row["robot_observable"]["ego_image"] = {"ref": ref}
        backend.frames.append((ref, np.full((4, 6, 3), 27, dtype=np.uint8)))
        return row

    def policy(actor, task):
        assert actor["ego_rgb"].shape == (4, 6, 3)
        assert actor["ego_rgb"].dtype == np.uint8
        assert np.all(actor["ego_rgb"] == 27)
        assert "must_not_reach_policy" not in repr((actor, task))
        actor["ego_rgb"][:] = 255
        actor["ego_image"]["ref"] = "wrong/ref"
        return {"hold_ticks": 6}

    backend._observation = observation
    result = backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test", "policy": policy, "max_actions": 2})
    assert all(np.all(pixels == 27) for _, pixels in backend.frames)
    for row in result["observations"]:
        actor = row["robot_observable"]
        assert "ego_rgb" not in actor
        assert actor["ego_image"]["ref"] == f"media/ego/{row['sample_id']}.png"


def test_initial_policy_stop_cannot_be_advertised_as_executed_native_action():
    backend = boundary_backend()
    result = backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test", "policy": lambda actor, task: None, "max_actions": 2})
    assert result["status"] == "invalid_vacuous"
    assert result["native_execution"]["executed"] is False
    assert result["actions"] == [] and backend.world.tick == 0
    assert not result["task_success"]


def test_policy_delivery_tracks_only_samples_actually_consumed():
    backend = boundary_backend()
    result = backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test", "policy": lambda actor, task: {"hold_ticks": 6}, "max_actions": 2})
    assert result["policy_observation_sample_ids"] == ["test_0", "test_6"]
    assert result["observations"][-1]["sample_id"] == "test_12"


def test_native_depth_is_delivered_as_a_copy_without_arrays_or_cargo_truth_in_the_recorded_actor():
    backend = boundary_backend()
    backend.depth_frames = []
    original = backend._observation

    def observation(attempt, epoch, tick):
        sample = original(attempt, epoch, tick)
        ref = f"media/depth/{sample['sample_id']}.npy"
        sample["robot_observable"]["ego_depth"] = {"ref": ref}
        sample["robot_observable"]["camera_calibration"] = {"head_to_optical_matrix": np.eye(4).tolist()}
        backend.depth_frames.append((ref, np.full((2, 3), .8, dtype=np.float32)))
        return sample

    def policy(actor, task):
        assert actor["ego_depth_m"].shape == (2, 3)
        np.testing.assert_allclose(actor["ego_depth_m"], .8)
        assert "world_fact" not in actor and "contact_prim_paths" not in actor
        actor["ego_depth_m"][:] = 99
        return {"hold_ticks": 6}

    backend._observation = observation
    result = backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "rgbd", "policy": policy, "max_actions": 2})
    assert all(np.all(depth == np.float32(.8)) for _, depth in backend.depth_frames)
    assert all("ego_depth_m" not in sample["robot_observable"] for sample in result["observations"])
    json.dumps(result["observations"], allow_nan=False)


def test_policy_exception_cannot_apply_or_fabricate_a_second_action():
    backend = boundary_backend()
    calls = 0

    def policy(actor, public_task):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("policy stopped unexpectedly")
        return {"hold_ticks": 6, "joint_positions": {"arm": 0.5}}

    with pytest.raises(RuntimeError, match="policy stopped unexpectedly"):
        backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test", "policy": policy, "max_actions": 2})
    assert backend.world.tick == 6
    assert backend.applied == [{"arm": 0.5}]
    assert backend.attempt_evidence["completed_physics_ticks"] == 6
    assert len(backend.attempt_evidence["actions"]) == 1
    assert len(backend.attempt_evidence["observations"]) == 2


def test_interrupted_policy_keeps_a_readable_prefix_without_a_success_marker(tmp_path):
    from tools.run_tote_exchange_eal import save_interrupted_prefix
    backend = boundary_backend()
    calls = 0

    def policy(actor, public_task):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted")
        return {"hold_ticks": 6}

    with pytest.raises(RuntimeError, match="interrupted"):
        backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test", "policy": policy, "max_actions": 3})
    backend.frames = []
    target = tmp_path / "failure_prefix"
    assert save_interrupted_prefix(target, backend) == str(target)
    receipt = json.loads((target / "prefix.json").read_text())
    assert receipt["agent_profile"] == "online_runtime"
    assert receipt["condition_id"] == "downstream_online_runtime"
    assert receipt["completed_physics_ticks"] == 6
    assert receipt["valid_for_metrics"] is False and receipt["finalized"] is False
    assert len((target / "action_edges.jsonl").read_text().splitlines()) == 1
    assert len((target / "observations.jsonl").read_text().splitlines()) == 2
    assert not (target / "FINALIZED").exists()


def test_invalid_policy_command_is_rejected_before_targets_or_physics_change():
    backend = boundary_backend()
    result = backend.run_attempt({"agent_profile": "online_runtime", "attempt_id": "test",
        "policy": lambda actor, task: {"set_object_pose": {}}, "max_actions": 1})
    assert result["status"] == "invalid_vacuous"
    assert result["generation_failure"]["kind"] == "invalid_policy_action"
    assert result["actions"] == [] and result["native_execution"]["executed"] is False
    assert result["valid_for_metrics"] is False
    assert backend.world.tick == 0 and not backend.applied
    assert backend.position_targets == {}


def test_aspire_cannot_add_engineering_workcell_map_before_any_native_action():
    backend = boundary_backend()
    with pytest.raises(ValueError, match="ASPIRE pinned boundary"):
        backend.run_attempt({"attempt_id": "test", "agent_profile": "aspire_reference",
                             "reference_workcell_map": True,
                             "policy": lambda actor, task: {"hold_ticks": 1}, "max_actions": 1})
    assert backend.world.tick == 0 and not backend.applied


def test_bundle_marks_ego_delivery_per_consumed_sample_not_per_attempt(tmp_path):
    from fede.eal.adapters.fake import FakeAdapter
    from tools.run_tote_exchange_eal import save_episode

    adapter = FakeAdapter(seed=6)
    adapter.start_episode({"episode_id": "delivery_unit_test"})
    result = adapter.run_attempt({"attempt_id": "attempt"})
    result["judgement"] = {"task_success": False, "conditions": {}, "evidence_errors": []}
    result["native_execution"] = {"executed": False, "scope": "unit_test_stub"}
    result["policy_observation_consumed"] = True
    result["policy_observation_sample_ids"] = [row["sample_id"] for row in result["observations"][:-1]]
    frames = []
    for row in result["observations"]:
        ref = f"media/ego/{row['sample_id']}.png"
        row["robot_observable"]["ego_image"] = {"ref": ref, "physics_tick": row["physics_tick"]}
        frames.append((ref, np.zeros((4, 4, 3), dtype=np.uint8)))
    backend = SimpleNamespace(episode={"episode_id": "delivery_unit_test"}, spec={},
        manifest={"variant": "base"}, stage_hash="0" * 64, frames=frames,
        terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    output = tmp_path / "bundle"
    save_episode(output, backend, result, {"id": "unit_test", "usd_sha256": "0" * 64}, diagnostic=True)
    delivered = [json.loads(line) for line in next(output.rglob("ego_delivered.jsonl")).read_text().splitlines()]
    assert all(row["delivered_to_control"] for row in delivered[:-1])
    assert delivered[-1]["delivered_to_control"] is False
