"""Collection actors share the direct-actor capability and replay boundaries."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from robotwin_worker.actors import ActorProxy, Pose, discover_actor_bindings
from robotwin_worker.executor import BlockExecutor
from robotwin_worker.facade import Facade
from robotwin_worker.task_runtime import RoboTwinTaskRuntime, _TaskBackend

from fede.generation.task_prompt import task_prompt
from fede_runtime.native_gate import check_native_program


class Actor:
    def __init__(self, name, x=0.0):
        self.name, self.x = name, x

    def get_name(self):
        return self.name

    def get_pose(self):
        return Pose((self.x, 0.0, 0.0))

    def get_components(self):
        return [SimpleNamespace(get_collision_shapes=lambda: ())]


def test_discovery_keeps_indices_aliases_and_only_public_actor_leaves():
    bottle, bread, sphere, hidden = [Actor(name) for name in ("bottle", "bread", "sphere", "hidden")]
    cycle = []
    cycle.append(cycle)
    task = SimpleNamespace(cup=bottle, bottles=[bottle, "private metadata", bread],
                           nested={"z": (sphere,), "_private": hidden, "metadata": "secret"},
                           _hidden=hidden, backend=hidden, arbitrary=SimpleNamespace(actor=hidden), cycle=cycle)
    task.lights = [SimpleNamespace(get_name=lambda: "light", get_pose=lambda: Pose((0, 0, 0)))]
    task.cameras = [SimpleNamespace(get_name=lambda: "camera", get_pose=lambda: Pose((0, 0, 0)),
                                   get_components=lambda: [SimpleNamespace(render=True)])]
    actors, collections = discover_actor_bindings(task)
    assert list(actors) == ["cup", "bottles[2]", "nested['z'][0]"]
    assert actors["bottles[2]"] is bread
    assert collections["bottles"]["items"] == [
        {"kind": "actor", "name": "cup"}, None, {"kind": "actor", "name": "bottles[2]"}]
    assert set(collections) == {"bottles", "nested"}
    assert "secret" not in json.dumps(collections) and "hidden" not in json.dumps(collections)
    reordered = SimpleNamespace(**dict(reversed(list(vars(task).items()))))
    assert discover_actor_bindings(reordered)[1] == collections


def test_collection_facade_uses_same_registered_proxies_and_p2_accounting():
    actor = Actor("bottle", 0.2)
    runtime = RoboTwinTaskRuntime(".")
    runtime.task = SimpleNamespace(bottles=[actor])
    runtime.actors, runtime.actor_collections = discover_actor_bindings(runtime.task)
    reads = []
    proxy = ActorProxy("bottles[0]", provider=runtime._actor_value,
                       ledger=lambda *args: reads.append(args), real_actor=actor)
    runtime.facade = Facade(actors=[proxy], actor_collections=runtime.actor_collections)
    runtime.facade._native_action_contract = True
    assert runtime.facade.bottles[0] is runtime.facade.registry.get("bottles[0]")
    runtime.facade._validate_actor(runtime.facade.bottles[0])
    assert runtime.facade.bottles[0].get_pose().p == (0.2, 0.0, 0.0)
    assert reads == [("bottles[0]", "get_pose", ())]
    native = _TaskBackend(runtime)._unwrap(proxy)
    assert native.get_pose().p == (0.2, 0.0, 0.0)
    assert runtime.facade.privileged_access[0]["source"] == "native_helper"
    with pytest.raises(TypeError):
        runtime.facade.bottles[0] = actor
    with pytest.raises(AttributeError):
        _ = runtime.facade._hidden


def test_collection_proxy_preserves_perceived_provider_without_oracle_read():
    def forbidden(*args):
        pytest.fail("collection access used an oracle pose")

    actor = SimpleNamespace(get_pose=forbidden, get_name=lambda: "bottle",
                            get_components=lambda: [SimpleNamespace(get_collision_shapes=lambda: ())])
    actors, collections = discover_actor_bindings(SimpleNamespace(bottles=[actor]))
    observed = []

    def perceive(name, method, args):
        observed.append((name, method))
        return Pose((0.4, 0.5, 0.6))

    proxy = ActorProxy(next(iter(actors)), provider=perceive)
    facade = Facade(actors=[proxy], actor_collections=collections)
    assert facade.bottles[0].get_pose().p == (0.4, 0.5, 0.6)
    assert observed == [("bottles[0]", "get_pose")]
    assert facade.privileged_access == []


def test_nested_actor_motion_changes_state_digest_and_warm_setup_rebinds():
    class Task:
        def __init__(self):
            self.bottles = [Actor("bottle", 0.1)]

    runtime = RoboTwinTaskRuntime(".")
    runtime.task = Task()
    runtime.actors, runtime.actor_collections = discover_actor_bindings(runtime.task)
    previous = runtime.task.bottles[0]
    before = runtime.digest()
    assert "bottles[0]" in runtime._state_values()
    previous.x = 0.9
    assert runtime.digest() != before
    RoboTwinTaskRuntime._reset_cached_task(runtime.task)
    runtime.actors, runtime.actor_collections = discover_actor_bindings(runtime.task)
    assert runtime.actors["bottles[0]"] is not previous
    assert runtime.digest() == before


def test_collection_manifest_allows_root_access_but_not_private_backend():
    actors, collections = discover_actor_bindings(SimpleNamespace(bottles=[Actor("bottle")]))
    setup = {"actor_registry": [{"name": name} for name in actors], "actor_collections": collections}
    prompt, attrs = task_prompt("Move the bottles", setup)
    assert "self.bottles[0]" in prompt and "bottles" in attrs
    assert "bottles[0]" not in attrs
    source = ('PROGRAM = {"schema": "fede.program.v1"}\n'
              'def block_01_read(self):\n    self.mem["pose"] = self.bottles[0].get_pose().p\n')
    assert check_native_program(source, self_attrs=attrs).ok
    proxy = ActorProxy("bottles[0]", provider=lambda *args: Pose((0.1, 0.2, 0.3)))
    facade = Facade(actors=[proxy], actor_collections=collections)
    facade._native_action_contract = True
    result = BlockExecutor(facade).run(source)
    assert result.ok and facade.mem["pose"] == (0.1, 0.2, 0.3)
    private = source.replace("self.bottles[0].get_pose().p", "self.backend")
    assert not check_native_program(private, self_attrs=attrs).ok
