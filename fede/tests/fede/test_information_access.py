"""Offline truth access and downstream robot-only access stay distinct."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fede.config import ConfigError, validate_config
from fede.execution import NativeExecutor
from fede.generation.feedback import build_recovery_feedback
from fede.generation.task_prompt import task_prompt
from fede_runtime.permissions import campaign_information_access, information_access
from tools.fede.robotwin_worker.executor import BlockExecutor
from tools.fede.robotwin_worker.facade import Facade
from tools.fede.robotwin_worker.information import task_context
from tools.fede.robotwin_worker.task_runtime import RoboTwinTaskRuntime


def campaign(**execution):
    return {"schema": "fede.campaign.v1", "backend": {"name": "robotwin2"},
        "generation": {}, "execution": execution, "recovery": {}, "grader": {},
        "monitor": {}, "storage": {}}


def test_cap_defaults_to_omniscient_offline_and_records_both_permissions():
    config = validate_config(campaign())
    assert config["execution"]["agent_profile"] == "offline_data_engine"
    assert config["execution"]["program_privilege"] == "P2"
    assert config["generation"]["prompt_privilege"] == "P0+P1+P2"
    assert config["information_access"]["world_fact_read"] is True
    spec = NativeExecutor(config).episode_spec({"task": "stack_blocks_two", "seed": 7})
    assert spec["information_access"] == config["information_access"]
    assert information_access(agent_profile="omniscient")["agent_profile"] == "offline_data_engine"


def test_online_profile_and_legacy_perceived_remain_robot_only():
    for execution in ({"agent_profile": "online_runtime"}, {"program_privilege": "perceived"}):
        access = campaign_information_access(validate_config(campaign(**execution)))
        assert access["agent_profile"] == "online_runtime"
        assert access["program_privilege"] == "perceived"
        assert access["prompt_privilege"] == "P0+P1"
        assert access["world_fact_read"] is False
    with pytest.raises(ConfigError, match="robot knowledge only"):
        validate_config(campaign(agent_profile="online_runtime", program_privilege="P2"))


def test_cell_role_switch_does_not_inherit_incompatible_resolved_defaults():
    offline = validate_config(campaign())
    for options in ({"agent_profile": "online_runtime"}, {"program_privilege": "perceived"}):
        access = campaign_information_access(offline, options)
        assert access["agent_profile"] == "online_runtime"
        assert access["prompt_privilege"] == "P0+P1"
        assert access["world_fact_read"] is False
    online = validate_config(campaign(agent_profile="online_runtime"))
    access = campaign_information_access(online, {"agent_profile": "offline_data_engine"})
    assert access["program_privilege"] == "P2" and access["prompt_privilege"] == "P0+P1+P2"


def test_online_worker_rejects_p2_override_before_facade_or_world_reads():
    runtime = RoboTwinTaskRuntime(".")
    runtime.spec = {"agent_profile": "online_runtime", "program_privilege": "perceived",
        "prompt_privilege": "P0+P1"}
    runtime.task = SimpleNamespace()
    runtime._make_facade = lambda *args: pytest.fail("unauthorized request reached the facade")
    result = runtime.run_attempt({"program_privilege": "P2",
        "program": 'PROGRAM={"schema":"fede.program.v1"}\ndef block_01_read(self):\n    pass\n'})
    assert result["status"] == "infra_error" and "robot knowledge only" in result["reason"]


def test_online_worker_inherits_perceived_privilege_when_request_omits_it():
    runtime = RoboTwinTaskRuntime(".")
    runtime.spec = {"agent_profile": "online_runtime", "program_privilege": "perceived",
        "prompt_privilege": "P0+P1"}
    runtime.task = SimpleNamespace()

    class ReachedFacade(Exception):
        pass

    def check_profile(*args):
        assert runtime._program_privilege == "perceived" and runtime._agent_profile == "online_runtime"
        raise ReachedFacade

    runtime._make_facade = check_profile
    with pytest.raises(ReachedFacade):
        runtime.run_attempt({"program": 'PROGRAM={"schema":"fede.program.v1"}\ndef block_01_read(self):\n    pass\n'})


def test_prompt_receives_authored_scene_geometry_world_and_robot_channels():
    setup = {"actor_registry": [{"name": "parcel"}], "oracle_state": {"parcel": {"position": [1, 2, 3]}},
        "world_fact": {"actors": {"parcel": {"position": [1, 2, 3]}}},
        "robot_observable": {"left": {"qpos": [0.2]}},
        "scene_metadata": {"authored_controller_geometry": {"grasp_offset": [0, 0, 0.03]}},
        "task_context": {"phase": "grasp", "stage_success_tag": False},
        "prompt_privileged_access": [{"method": "world_fact", "privilege": "P2"}]}
    prompt, attrs = task_prompt("Sort the parcel", setup)
    assert '"stage_success_tag": false' in prompt
    assert "authored_controller_geometry" in prompt and '"qpos": [0.2]' in prompt
    assert "world_fact" in attrs and "task_context" in attrs
    restricted, restricted_attrs = task_prompt("Sort the parcel", setup,
        generator={"agent_profile": "online_runtime", "program_privilege": "perceived"})
    assert "authored_controller_geometry" not in restricted
    assert "stage_success_tag" not in restricted
    assert "world_fact" not in restricted_attrs
    with pytest.raises(ValueError, match="world-fact channel"):
        task_prompt("Sort the parcel", setup,
            generator={"agent_profile": "online_runtime", "program_privilege": "perceived"},
            feedback={"privileged_generation_context": {"world_fact": {"position": [1, 2, 3]}}})


def test_world_reads_are_fresh_copied_and_audited_without_simulator_mutation():
    physical = {"actors": {"parcel": {"position": [0.2, 0.1, 0.0]}}}
    facade = Facade(information_readers={"world_fact": lambda: physical})
    result = BlockExecutor(facade).run('''PROGRAM = {"schema": "fede.program.v1"}
def block_01_inspect(self):
    truth = self.world_fact()
    self.mem["x"] = truth["actors"]["parcel"]["position"][0]
    truth["actors"]["parcel"]["position"][0] = 99
''')
    assert result.ok
    assert facade.mem["x"] == 0.2 and physical["actors"]["parcel"]["position"][0] == 0.2
    assert facade.privileged_access[0]["source"] == "offline_data_engine"
    physical["actors"]["parcel"]["position"][0] = 0.4
    assert facade.world_fact()["actors"]["parcel"]["position"][0] == 0.4
    restricted = BlockExecutor(Facade()).run('''PROGRAM = {"schema": "fede.program.v1"}
def block_01_inspect(self):
    self.mem["truth"] = self.world_fact()
''')
    assert not restricted.ok and "capability manifest" in restricted.error


def test_authored_task_snapshot_preserves_phase_geometry_and_no_live_handles():
    actor = object()
    task = SimpleNamespace(phase="handover", grasp_geometry=[0, 0, 0.03],
        parcel=actor, scene=object(), _stage_tag=True)
    context = task_context(task, {"parcel": actor})
    assert context["authored_state"]["phase"] == "handover"
    assert context["authored_state"]["grasp_geometry"] == [0, 0, 0.03]
    assert context["authored_state"]["parcel"] == {"actor_ref": "parcel"}
    assert context["authored_state"]["_stage_tag"] is True
    assert "scene" not in context["authored_state"]


def test_offline_task_controller_source_is_queryable_and_confined_to_checkout(tmp_path):
    source = tmp_path / "envs" / "sorting.py"
    source.parent.mkdir()
    source.write_text("class sorting:\n    def play_once(self):\n        return 'authored trajectory'\n")
    runtime = RoboTwinTaskRuntime(tmp_path)
    runtime.spec = {"task": "sorting"}
    runtime.task = SimpleNamespace(phase="grasp")
    metadata = runtime._task_context(include_controller_source=False)["authored_controller"]
    assert metadata["available"] is True and "source" not in metadata
    authored = runtime._task_context()["authored_controller"]
    assert authored["source"] == source.read_text() and authored["sha256"] == metadata["sha256"]
    source.unlink()
    source.symlink_to(tmp_path.parent / "outside_task.py")
    assert runtime._task_context()["authored_controller"]["available"] is False


def test_privileged_recovery_channel_requires_explicit_offline_role():
    parent = {"attempt_id": "parent", "ticks": 15,
        "generation_context": {"world_fact": {"position": [1, 2, 3]},
                               "robot_observable": {"qpos": [0.2]}}}
    online = build_recovery_feedback(parent, tiers=("F0",))
    offline = build_recovery_feedback(parent, tiers=("F0",), agent_profile="offline_data_engine")
    assert "privileged_generation_context" not in online
    assert offline["privileged_generation_context"]["context"] == parent["generation_context"]
    assert offline["privileged_generation_context"]["source"] == "parent_attempt_endpoint"


def test_world_snapshot_reads_current_pose_and_native_contact_evidence():
    from tools.fede.robotwin_worker.actors import Pose

    position = [0.2, 0.1, 0.0]
    point = SimpleNamespace(position=[0.2, 0.1, 0.0], normal=[0, 0, 1], impulse=[0, 0, 0.5], separation=-0.001)
    contact = SimpleNamespace(bodies=[SimpleNamespace(entity=SimpleNamespace(name="parcel")),
        SimpleNamespace(entity=SimpleNamespace(name="finger"))], points=[point])
    actor = SimpleNamespace(get_pose=lambda: Pose(tuple(position)), get_name=lambda: "parcel",
        get_components=lambda: [SimpleNamespace(linear_velocity=[0, 0, 0.1], angular_velocity=[0, 0, 0], mass=0.2)],
        config={"grasp_offset": [0, 0, 0.03]})
    runtime = RoboTwinTaskRuntime(".")
    runtime.task = SimpleNamespace(scene=SimpleNamespace(get_contacts=lambda: [contact]))
    runtime.actors = {"parcel": actor}
    runtime.tick = 17
    facts = runtime._world_fact()
    assert facts["physics_tick"] == 17
    assert facts["actors"]["parcel"]["bodies"][0]["mass"] == 0.2
    assert facts["contacts"]["pairs"][0]["points"][0]["impulse"] == [0, 0, 0.5]
    facts["actors"]["parcel"]["position"][0] = 99
    position[0] = 0.4
    assert runtime._world_fact()["actors"]["parcel"]["position"][0] == 0.4
    assert runtime._world_fact(include_physics=False)["source_fidelity"] == "native_post_step"
