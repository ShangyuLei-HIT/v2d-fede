"""Read-only actor registry proxies with privileged-access accounting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


def discover_actor_bindings(task):
    """Collect public actors, traversing only built-in actor containers.

    Paths identify physical actors deterministically. Container descriptors contain
    only actor references, never task/backend objects or unrelated metadata.
    """
    public = {name: value for name, value in vars(task).items()
              if name.isidentifier() and not name.startswith("_")
              and name not in {"backend", "registry", "scene", "robot"}}
    actors = {}
    identities = {}

    def is_actor(value):
        if not (callable(getattr(value, "get_pose", None)) and callable(getattr(value, "get_name", None))):
            return False
        native = getattr(value, "actor", value)
        if callable(getattr(native, "get_links", None)):
            return True
        components = getattr(native, "get_components", None)
        # Lights/cameras also expose pose and name. Only physical rigid bodies
        # and articulations are actors; inspecting their structure reads no pose.
        return callable(components) and any(
            callable(getattr(component, "get_collision_shapes", None)) for component in components())

    # Preserve existing direct attribute names, preferring them over nested aliases.
    for name, value in public.items():
        if is_actor(value):
            actors[name] = value
            identities.setdefault(id(value), name)

    def visit(value, path, parents):
        if is_actor(value):
            name = identities.get(id(value))
            if name is None:
                name = path
                actors[name] = value
                identities[id(value)] = name
            return {"kind": "actor", "name": name}
        if type(value) not in {list, tuple, dict} or id(value) in parents:
            return None
        parents = parents | {id(value)}
        if isinstance(value, dict):
            keys = sorted((key for key in value if type(key) in {str, int}
                           and not (isinstance(key, str) and key.startswith("_"))),
                          key=lambda key: (type(key).__name__, repr(key)))
            items = [[key, visit(value[key], f"{path}[{key!r}]", parents)] for key in keys]
            items = [[key, child] for key, child in items if child is not None]
            return {"kind": "dict", "items": items} if items else None
        items = [visit(child, f"{path}[{index}]", parents) for index, child in enumerate(value)]
        if not any(child is not None for child in items):
            return None
        return {"kind": "tuple" if isinstance(value, tuple) else "list", "items": items}

    collections = {}
    for name in sorted(public):
        if type(public[name]) in {list, tuple, dict}:
            descriptor = visit(public[name], name, set())
            if descriptor is not None:
                collections[name] = descriptor
    return actors, collections


@dataclass(frozen=True)
class Pose:
    p: tuple[float, ...]
    q: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0)

    def as_list(self):
        return [*self.p, *self.q]


class ActorProxy:
    def __init__(
        self,
        name: str,
        category: str = "",
        provider: Callable[[str, str, tuple], Any] | None = None,
        ledger=None,
        real_actor=None,
    ):
        self.name = name
        self.category = category
        self._provider = provider
        self._ledger = ledger
        self._real_actor = real_actor

    def _read(self, method, *args):
        if self._ledger is not None:
            self._ledger(self.name, method, args)
        if self._provider is None:
            return None
        return self._provider(self.name, method, args)

    def get_pose(self):
        return self._read("get_pose")

    def get_functional_point(self, index=0, kind="pose"):
        return self._read("get_functional_point", index, kind)

    def get_contact_point(self, index=0, kind="pose"):
        return self._read("get_contact_point", index, kind)

    def get_qpos(self):
        return self._read("get_qpos")


class ActorRegistry:
    def __init__(self, actors=(), *, collections=None):
        self._actors = {a.name: a for a in actors}
        self._collections = {name: self._bind(value) for name, value in (collections or {}).items()}

    def _bind(self, descriptor):
        if descriptor is None:
            return None
        kind = descriptor["kind"]
        if kind == "actor":
            return self._actors[descriptor["name"]]
        if kind in {"list", "tuple"}:
            return tuple(self._bind(item) for item in descriptor["items"])
        if kind == "dict":
            return MappingProxyType({key: self._bind(item) for key, item in descriptor["items"]})
        raise ValueError(f"unsupported actor collection descriptor: {kind}")

    def collection_names(self):
        return tuple(self._collections)

    def collection(self, name):
        return self._collections[name]

    def add(self, actor):
        self._actors[actor.name] = actor

    def get(self, name):
        return self._actors[name]

    def names(self):
        return tuple(self._actors)

    def __getattr__(self, name):
        try:
            return self._actors[name]
        except KeyError:
            raise AttributeError(name)


class AuditedNativeActor:
    """Keep native helper queries inside the same P2 accounting boundary."""

    def __init__(self, actor, name, ledger):
        self._actor, self._name, self._ledger = actor, name, ledger

    def __getattr__(self, name):
        value = getattr(self._actor, name)
        if name not in {
            "get_pose",
            "get_contact_point",
            "get_functional_point",
            "get_qpos",
            "iter_contact_points",
        }:
            return value

        def read(*args, **kwargs):
            self._ledger(self._name, name, args)
            return value(*args, **kwargs)

        return read
