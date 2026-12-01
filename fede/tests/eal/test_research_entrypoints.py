"""Native entrypoint binding with real task-context code and fake drivers only."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.eal.native_budget import activate_native_budget_guard
from fede.eal.native_task_context import bind_callback_context
from fede.eal.research_entrypoints import FrozenNativeAgent
from fede.eal.schema import sha256
from fede.eal.interactive_trial import InteractiveTrialDriver as RealTrialDriver, source_sha256


class FakeDriver:
    """Captures factory semantics without importing a model or native runtime."""
    def __init__(self, config, output):
        self.config = config
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.memory = config["initial_memory"]
        self.calls = []
        self.feedback = []
        self.policy_error = self.feedback_error = None
        self.report_count = 0

    def sorting_policy(self, observation):
        self.calls.append((copy.deepcopy(observation),))
        self.memory["seen"].append(observation["robot_observable"]["frame_id"])
        if self.policy_error:
            raise self.policy_error
        return {"seconds": .1}

    def tote_policy(self, observation, public_task):
        self.calls.append((copy.deepcopy(observation), copy.deepcopy(public_task)))
        self.memory["seen"].append(observation["robot_observable"]["frame_id"])
        if self.policy_error:
            raise self.policy_error
        return {"hold_ticks": 2}

    def __call__(self, observation, public_task=None):
        return (self.sorting_policy(observation) if public_task is None else
                self.tote_policy(observation, public_task))

    def record_native_feedback(self, feedback, *, repair=True):
        self.feedback.append((copy.deepcopy(feedback), repair))
        if self.feedback_error:
            raise self.feedback_error
        return {"recorded": True, "repair": repair}

    def report(self):
        self.report_count += 1
        return {"physical_episode_id": self.config["physical_episode_id"],
            "agent_revision_id": self.config["agent_revision_id"], "final_memory": copy.deepcopy(self.memory),
            "driver_calls": len(self.calls), "feedback_count": len(self.feedback),
            "task_success": None, "cpu_fixture_only": True}


@pytest.fixture
def environment(tmp_path, monkeypatch):
    instances = []
    def factory(config, output):
        driver = FakeDriver(config, output)
        instances.append(driver)
        return driver
    monkeypatch.setattr("fede.eal.interactive_trial.InteractiveTrialDriver", factory)
    # Use the real binder to produce the exact native guard attributes. Scene
    # validation/physics are unnecessary for this factory contract.
    monkeypatch.setattr("fede.eal.scenes.generator.load_scene",
                        lambda path: json.loads(Path(path).read_text()))
    configurations = {}
    for task, robot in (("logistics_sorting", "g1_dex3"), ("tote_exchange", "pal_tiago_dual")):
        configurations[task + "/" + robot] = {"task": task, "robot": robot,
            "initial_memory": {"seen": [], "nested": {"frozen": "initial"}},
            "skill_manifest": {"skill": sha256("round-frozen-skill")},
            "generation_config": {"model": "gpt-6.1-sol"},
            "trial_id": "must_be_replaced", "physical_episode_id": "must_be_replaced",
            "agent_revision_id": "must_be_replaced"}

    def launch(episode_id="root_1", *, task="logistics_sorting", frame=0, scene_directory=False,
               remaining=37.5, native_limit=120., agent="cap"):
        robot = "g1_dex3" if task == "logistics_sorting" else "pal_tiago_dual"
        native = tmp_path / episode_id / "native"
        native.mkdir(parents=True, exist_ok=True)
        scene = tmp_path / episode_id / "scene"
        scene.mkdir(parents=True, exist_ok=True)
        manifest = {"embodiment": {"id": robot}, "task": {"id": task},
            "scene_spec_hash": sha256({"episode_id": episode_id, "kind": "spec"}),
            "scene_content_hash": sha256({"episode_id": episode_id, "kind": "content"})}
        manifest_path = scene / "scene_manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        request = {"scene_manifest": str(manifest_path), "work_order": {"horizon": "short"},
            "episode_context": {"episode_id": episode_id, "execution_seed": 9, "agent_seed": 17},
            "execution_binding": {"physical_episode_id": episode_id,
                "agent_bundle_hash": sha256({"round_agent": agent}), "execution_role": "round_evaluation"}}
        request_path = native / "native_request.json"
        request_path.write_text(json.dumps(request))
        monkeypatch.setenv("FEDE_EAL_SCENE_MANIFEST", str(scene if scene_directory else manifest_path))
        monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(native / "provider_usage"))
        job = {"task_id": task, "goal": "actual launch public task"}
        actor = {"world_fact": {"fixture_pose": [1., 2., 3.]}, "robot_observable": {
            "frame_id": frame, "job_instruction": copy.deepcopy(job)}}
        guard = SimpleNamespace(budget={"provider_timeout_seconds": native_limit},
                                remaining_wall=lambda: remaining)
        args = (actor,) if task == "logistics_sorting" else (actor, job)
        bind_callback_context(guard, request, task, args, {"revision_sha256": sha256("attached sources"),
            "agent_profile": "offline_data_engine" if agent == "cap" else "aspire_reference"})
        return SimpleNamespace(guard=guard, request=request, request_path=request_path,
            manifest_path=manifest_path, output=native / "agent_trial", actor=actor, job=job, robot=robot)

    return SimpleNamespace(configurations=configurations, instances=instances, launch=launch,
                           factory=factory, monkeypatch=monkeypatch)


def invoke(agent, launch, task="logistics_sorting"):
    with activate_native_budget_guard(launch.guard):
        if task == "logistics_sorting":
            return agent.sorting_policy(launch.actor)
        return agent.tote_policy(launch.actor, launch.job)


@pytest.mark.parametrize("scene_directory", [False, True])
@pytest.mark.parametrize("task", ["logistics_sorting", "tote_exchange"])
def test_actual_native_task_root_and_robot_select_exact_frozen_config(environment, task, scene_directory):
    env = environment
    launch = env.launch(task=task, scene_directory=scene_directory)
    frozen_hash = sha256(env.configurations)
    agent = FrozenNativeAgent("cap", env.configurations, frozen_hash)
    command = invoke(agent, launch, task)
    driver = env.instances[0]
    assert command == ({"seconds": .1} if task == "logistics_sorting" else {"hold_ticks": 2})
    assert driver.config["task"] == task and driver.config["robot"] == launch.robot
    assert driver.config["trial_id"] == driver.config["physical_episode_id"] == "root_1"
    assert driver.config["agent_revision_id"] == launch.request["execution_binding"]["agent_bundle_hash"]
    assert driver.output == launch.output
    assert driver.calls[0][0] == launch.actor
    if task == "tote_exchange":
        assert driver.calls[0][1] == launch.job
    report = json.loads((launch.output / "report.json").read_text())
    assert report["resources_sha256"] == frozen_hash
    assert report["physical_episode_id"] == "root_1"
    assert report["task"] == task and report["robot"] == launch.robot and report["agent"] == "cap"
    assert report["report_sequence"] == 1 and report["task_success"] is None


def test_same_root_reuses_local_memory_but_each_root_starts_from_frozen_initial_memory(environment):
    env = environment
    frozen_hash = sha256(env.configurations)
    one = FrozenNativeAgent("cap", env.configurations, frozen_hash)
    first = env.launch("root_1", frame=1)
    invoke(one, first)
    first.actor["robot_observable"]["frame_id"] = 2
    invoke(one, first)
    assert len(env.instances) == 1 and env.instances[0].memory["seen"] == [1, 2]
    # Mutating caller-owned state does not change either frozen initializer.
    env.configurations["logistics_sorting/g1_dex3"]["initial_memory"]["seen"].append("caller")
    two = FrozenNativeAgent("cap", one.configurations, one.resources_hash)
    second = env.launch("root_2", frame=9)
    invoke(two, second)
    assert len(env.instances) == 2
    assert env.instances[1].memory["seen"] == [9]
    assert one.configurations["logistics_sorting/g1_dex3"]["initial_memory"]["seen"] == []
    assert env.instances[0].config["physical_episode_id"] == "root_1"
    assert env.instances[1].config["physical_episode_id"] == "root_2"


@pytest.mark.parametrize("context", [None, {}, {"task": "tote_exchange"}])
def test_missing_or_wrong_actual_task_context_stops_before_any_driver(environment, context):
    env = environment
    launch = env.launch()
    launch.guard.task_context = context
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    with activate_native_budget_guard(launch.guard), pytest.raises(ValueError, match="actual native task context"):
        agent.sorting_policy(launch.actor)
    assert not env.instances and not launch.output.exists()


def test_no_active_native_guard_cannot_instantiate_driver(environment):
    env = environment
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    with pytest.raises(ValueError, match="actual native task context"):
        agent.sorting_policy({})
    assert not env.instances


@pytest.mark.parametrize("damage", ["binding_episode", "guard_episode_hash", "missing_guard_episode_hash"])
def test_physical_root_must_match_both_native_launch_and_actual_callback(environment, damage):
    env = environment
    launch = env.launch()
    if damage == "binding_episode":
        launch.request["execution_binding"]["physical_episode_id"] = "different_root"
        launch.request_path.write_text(json.dumps(launch.request))
    elif damage == "guard_episode_hash":
        launch.guard.task_context["episode_context_sha256"] = sha256({"episode_id": "different_root"})
    else:
        launch.guard.task_context.pop("episode_context_sha256")
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    with pytest.raises(ValueError, match="root identity"):
        invoke(agent, launch)
    assert not env.instances


@pytest.mark.parametrize("switch", ["root", "guard", "request_path", "agent_bundle"])
def test_initialized_driver_cannot_switch_actual_physical_root_or_launch(environment, switch):
    env = environment
    first = env.launch("root_1", frame=1)
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    invoke(agent, first)
    if switch == "root":
        changed = env.launch("root_2", frame=9)
    elif switch == "guard":
        changed = copy.copy(first)
        changed.guard = copy.copy(first.guard)
    elif switch == "request_path":
        changed = copy.copy(first)
        new_native = first.request_path.parent.parent / "second_native_path"
        new_native.mkdir()
        (new_native / "native_request.json").write_text(first.request_path.read_text())
        env.monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(new_native / "provider_usage"))
    else:
        changed = first
        request = copy.deepcopy(first.request)
        request["execution_binding"]["agent_bundle_hash"] = sha256("unfrozen Agent")
        first.request_path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="cannot switch physical root"):
        invoke(agent, changed)
    assert len(env.instances) == 1 and env.instances[0].memory["seen"] == [1]


def test_driver_failure_still_publishes_latest_report_without_changing_native_verdict(environment):
    env = environment
    launch = env.launch()
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    invoke(agent, launch)
    driver = env.instances[0]
    driver.policy_error = RuntimeError("injected generated program failure")
    launch.actor["robot_observable"]["frame_id"] = 11
    with pytest.raises(RuntimeError, match="generated program failure"):
        invoke(agent, launch)
    report = json.loads((launch.output / "report.json").read_text())
    assert report["report_sequence"] == 2
    assert report["driver_calls"] == 2 and report["final_memory"]["seen"] == [0, 11]
    assert report["task_success"] is None and driver.report_count == 2
    assert not (launch.output / ".report.tmp").exists()


def test_adapter_without_identity_fields_gets_the_actual_bound_launch_identity(environment):
    env = environment
    launch = env.launch()
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    invoke(agent, launch)
    # The real ASPIRE adapter reports its execution/memory state but does not
    # currently add physical_episode_id or agent_revision_id itself.
    agent.driver.report = lambda: {"recovery_attempted": False, "memory": {"local": True}}
    agent._report()
    report = json.loads((launch.output / "report.json").read_text())
    assert report["physical_episode_id"] == launch.request["execution_binding"]["physical_episode_id"]
    assert report["agent_revision_id"] == launch.request["execution_binding"]["agent_bundle_hash"]
    assert report["resources_sha256"] == agent.resources_hash


@pytest.mark.parametrize("field", ["physical_episode_id", "agent_revision_id"])
def test_adapter_report_with_wrong_bound_identity_is_rejected(environment, field):
    env = environment
    launch = env.launch()
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    invoke(agent, launch)
    previous = (launch.output / "report.json").read_bytes()
    agent.driver.report = lambda: {field: "different_identity", "recovery_attempted": False}
    with pytest.raises(ValueError, match="report changed its frozen"):
        agent._report()
    assert (launch.output / "report.json").read_bytes() == previous


def test_native_feedback_forwards_repair_flag_and_reports_even_if_driver_rejects(environment):
    env = environment
    launch = env.launch()
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    with pytest.raises(ValueError, match="before Agent initialization"):
        agent.record_native_feedback({"unapplied": True})
    invoke(agent, launch)
    feedback = {"command_applied": False, "physics_advanced": False, "error": "native duration rejection"}
    assert agent.record_native_feedback(feedback, repair=False) == {"recorded": True, "repair": False}
    driver = env.instances[0]
    assert driver.feedback == [(feedback, False)]
    assert json.loads((launch.output / "report.json").read_text())["report_sequence"] == 2
    driver.feedback_error = RuntimeError("injected feedback rejection")
    with pytest.raises(RuntimeError, match="feedback rejection"):
        agent.record_native_feedback(feedback, repair=True)
    assert driver.feedback[-1] == (feedback, True)
    report = json.loads((launch.output / "report.json").read_text())
    assert report["report_sequence"] == 3 and report["feedback_count"] == 2


@pytest.mark.parametrize("after_initialize", [False, True])
def test_mutating_frozen_skill_or_initial_memory_rejects_before_driver_use(environment, after_initialize):
    env = environment
    launch = env.launch()
    agent = FrozenNativeAgent("cap", env.configurations, sha256(env.configurations))
    if after_initialize:
        invoke(agent, launch)
    agent.configurations["logistics_sorting/g1_dex3"]["initial_memory"]["seen"].append("leaked prior trial")
    with pytest.raises(ValueError, match="resources drifted"):
        invoke(agent, launch)
    assert len(env.instances) == int(after_initialize)
    if after_initialize:
        assert env.instances[0].memory["seen"] == [0]


@pytest.mark.parametrize("agent,expected", [("unsupported", None), ("cap", sha256("wrong resource bundle"))])
def test_invalid_agent_or_resource_hash_rejected_at_construction(environment, agent, expected):
    env = environment
    with pytest.raises(ValueError, match="resources changed"):
        FrozenNativeAgent(agent, env.configurations, expected or sha256(env.configurations))
    assert not env.instances


@pytest.mark.parametrize("task", ["logistics_sorting", "tote_exchange"])
@pytest.mark.parametrize("remaining,limit", [(37.5, 120.), (900., 120.)])
@pytest.mark.parametrize("transport", ["codex-cli", "openai-compatible"])
def test_aspire_factory_uses_frozen_route_native_timeout_and_detached_configuration(
        environment, task, remaining, limit, transport):
    env = environment
    launch = env.launch(task=task, remaining=remaining, native_limit=limit, agent="aspire")
    configurations = copy.deepcopy(env.configurations)
    key = task + "/" + launch.robot
    generation = {"model": "gpt-6.1-sol", "reasoning_effort": "medium"}
    if transport == "openai-compatible":
        generation = {"model": "deepseek-v4.1-flash", "generation_provider": {
            "provider": transport, "endpoint": "https://provider.invalid/v1", "api_key_env": "NOT_READ_IN_CPU_TEST",
            "reasoning_effort": "high", "thinking_type": "enabled"}}
    configurations[key]["generation_config"] = generation
    provider = object()
    backend_calls, factory_calls = [], []
    def backend(route, timeout):
        backend_calls.append((copy.deepcopy(route), timeout))
        return provider
    def factory(config, actual_provider, output):
        factory_calls.append((config, actual_provider, output))
        return FakeDriver(config, output)
    env.monkeypatch.setattr("tools.fede.run_cap_continuous._generation_backend", backend)
    env.monkeypatch.setattr("fede.eal.aspire_trial.make_aspire_trial_callback", factory)
    agent = FrozenNativeAgent("aspire", configurations, sha256(configurations))
    invoke(agent, launch, task)
    invoke(agent, launch, task)
    assert len(backend_calls) == len(factory_calls) == 1
    route, timeout = backend_calls[0]
    assert route["provider"] == transport and route["model"] == generation["model"]
    if transport == "openai-compatible":
        assert route["endpoint"] == "https://provider.invalid/v1"
        assert route["api_key_env"] == "NOT_READ_IN_CPU_TEST"
        assert route["thinking_type"] == "enabled" and route["reasoning_effort"] == "high"
    else:
        assert route["reasoning_effort"] == "medium"
    assert timeout == min(remaining, limit)
    config, actual_provider, output = factory_calls[0]
    assert actual_provider is provider and output == launch.output
    assert "generation_config" not in config
    assert agent.configurations[key]["generation_config"] == generation
    assert configurations[key]["initial_memory"]["seen"] == []
    assert config["physical_episode_id"] == "root_1"
    assert config["agent_revision_id"] == launch.request["execution_binding"]["agent_bundle_hash"]
    assert config["initial_memory"]["seen"] == [0, 0]
    report = json.loads((launch.output / "report.json").read_text())
    assert report["agent"] == "aspire" and report["report_sequence"] == 2


@pytest.mark.parametrize("task", ["logistics_sorting", "tote_exchange"])
def test_real_cap_driver_factory_chain_uses_initial_program_without_model_or_physics(environment, task):
    from fede.eal.comparison import budget_for
    from fede.eal.native_budget import NativeBudgetGuard
    env = environment
    launch = env.launch(task=task)
    env.monkeypatch.setattr("fede.eal.interactive_trial.InteractiveTrialDriver", RealTrialDriver)
    env.monkeypatch.setattr("tools.fede.run_cap_continuous._generation_backend",
                           lambda *args: pytest.fail("frozen initial program must not dispatch a model"))
    command = {"seconds": .1} if task == "logistics_sorting" else {"hold_ticks": 2}
    source = ("def policy(observation, memory, public_task):\n"
              "    memory['seen'].append(observation['robot_observable']['frame_id'])\n"
              "    return " + repr(command) + "\n")
    configuration = {"schema": "fede.eal.frozen_trial_policy.v1", "task": task,
        "agent_revision_id": "replaced-by-native-launch", "harness_sha256": sha256("cpu frozen harness"),
        "skill_manifest": {}, "initial_memory": {"seen": []}, "initial_contract": {},
        "generation_config": {"model": "gpt-6.1-sol"}, "initial_program": {
            "revision_id": "synthetic_static_initial", "source": source, "source_sha256": source_sha256(source)}}
    configurations = {task + "/" + launch.robot: configuration}
    budget_config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    launch.guard = NativeBudgetGuard(budget_for(budget_config, task, 1, 100))
    args = (launch.actor,) if task == "logistics_sorting" else (launch.actor, launch.job)
    bind_callback_context(launch.guard, launch.request, task, args,
        {"revision_sha256": sha256("attached source fixture"), "agent_profile": "offline_data_engine"})
    agent = FrozenNativeAgent("cap", configurations, sha256(configurations))
    assert invoke(agent, launch, task) == command
    assert isinstance(agent.driver, RealTrialDriver) and not env.instances
    report = json.loads((launch.output / "report.json").read_text())
    assert report["physical_episode_id"] == "root_1"
    assert report["agent_revision_id"] == launch.request["execution_binding"]["agent_bundle_hash"]
    assert report["final_memory"] == {"seen": [0]}
    assert configurations[task + "/" + launch.robot]["initial_memory"] == {"seen": []}
    assert report["provider_requests"] == 0 and report["commands_emitted"] == 1
    assert report["recovery_attempted"] is False and report["task_success"] is None
    assert launch.guard.used["provider_calls"] == launch.guard.used["native_commands"] == 0
