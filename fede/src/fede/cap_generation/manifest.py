"""Capability manifest generation for the FEDE facade."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Capability:
    name: str
    signature: str
    privilege: str = "P0"
    doc: str = ""


@dataclass(frozen=True)
class CapabilityManifest:
    version: str = "cap-api-1"
    capabilities: tuple[Capability, ...] = ()
    hash: str = ""

    def as_dict(self):
        caps = [asdict(c) for c in self.capabilities]
        body = {"version": self.version, "capabilities": caps}
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return {**body, "hash": "sha256:" + digest}


def manifest_from_facade(
    facade: type | object, *, version: str = "cap-api-1"
) -> CapabilityManifest:
    caps = []
    for name in dir(facade):
        if name.startswith("_"):
            continue
        value = getattr(facade, name, None)
        if callable(value):
            try:
                sig = str(inspect.signature(value))
            except (TypeError, ValueError):
                sig = "(...)"
            privilege = "P2" if name in {"grasp_actor", "place_actor", "held_actor"} else "P0"
            caps.append(Capability(name, sig, privilege, inspect.getdoc(value) or ""))
    caps.sort(key=lambda c: c.name)
    return CapabilityManifest(version, tuple(caps))


def render_manifest(manifest: CapabilityManifest | Any) -> str:
    data = manifest.as_dict() if hasattr(manifest, "as_dict") else manifest
    lines = [f"Capability manifest {data['version']} (hash {data['hash']})"]
    for item in data["capabilities"]:
        lines.append(
            f"- self.{item['name']}{item['signature']} [{item['privilege']}] {item['doc']}"
        )
    return "\n".join(lines)
