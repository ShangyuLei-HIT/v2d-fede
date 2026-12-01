"""Closed scene documents and content identities, separate from EAL v1 records.

These validators check wire contracts, identity and reference consistency. They
do not replace the independent USD geometry checker or native qualification.
The compiler owns content files; qualification and measured native state remain
separate receipts so evidence cannot change the scene's content identity.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from fede.eal.schema import SchemaError, canonical_bytes, sha256

from .geometry import quaternion_xyzw, resolve_frame
from .random import (
    RNG_ALGORITHM,
    RNG_VERSION,
    SEED_POLICY_VERSION,
    STREAM_NAMES,
    derive_stream_seed,
    seed32,
    validate_seed,
)

SCENE_SPEC_SCHEMA = "fede.eal.scene_spec.v1"
SCENE_MANIFEST_SCHEMA = "fede.eal.scene_manifest.v1"
QUALIFICATION_SCHEMA = "fede.eal.scene_qualification.v1"
GENERATION_ATTEMPT_SCHEMA = "fede.eal.scene_generation_attempt.v1"
UNITS = {"length": "m", "angle": "rad", "up_axis": "Z", "quaternion": "xyzw"}
FAILURE_CLASSES = frozenset({
    "constraint_rejected", "physics_unstable", "feasibility_unknown",
    "dependency_error", "budget_exhausted",
})
TASK_ROLES = {
    "logistics_sorting": {"supply_fixture", "parcel", "conveyor", "scanner",
                          "reject_region", "distractor", "fixture", "robot"},
    "tote_exchange": {"shelf", "target_slot", "tote", "goods", "destination",
                      "spare_region", "terminal", "distractor", "fixture", "robot"},
}
BINDING_ROLES = {
    "logistics_sorting": {"supply_fixture", "task_parcels", "conveyor", "scanner",
                          "reject_region", "distractors", "robot"},
    "tote_exchange": {"target_slot", "loaded_tote", "target_goods", "old_tote_destination",
                      "spare_totes", "terminal", "shelves", "spare_region",
                      "distractors", "robot"},
}
REQUIRED_BINDINGS = {
    "logistics_sorting": {"supply_fixture", "task_parcels", "conveyor", "scanner"},
    "tote_exchange": {"target_slot", "loaded_tote", "target_goods",
                      "old_tote_destination", "spare_totes", "terminal"},
}
CERTIFICATION_VERSION_KEYS = frozenset({
    "robot", "controller", "physics", "grader", "validator", "task", "sensors",
    "action_contract", "observation_contract",
})
_SHA = re.compile(r"sha256:[0-9a-f]{64}\Z")
canonical_hash = sha256


def _closed(value: Any, required: set[str], optional: set[str], label: str) -> dict:
    if not isinstance(value, Mapping):
        raise SchemaError(f"{label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise SchemaError(f"{label} keys must be strings")
    missing, unknown = required - value.keys(), value.keys() - required - optional
    if missing:
        raise SchemaError(f"{label} missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise SchemaError(f"{label} unknown fields: {', '.join(sorted(unknown))}")
    return dict(value)


def _object(value: Any, label: str) -> dict:
    if not isinstance(value, Mapping):
        raise SchemaError(f"{label} must be an object")
    return dict(value)


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise SchemaError(f"{label} must be a nonempty string")
    return value


def _uint(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SchemaError(f"{label} must be a nonnegative integer")
    return value


def _number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise SchemaError(f"{label} must be finite numeric data")
    if minimum is not None and value < minimum:
        raise SchemaError(f"{label} must be at least {minimum}")
    return float(value)


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise SchemaError(f"{label} must be a sha256: digest with 64 lowercase hex digits")
    return value


def logical_path(value: Any) -> str:
    """Reject path traversal, absolute paths and noncanonical path aliases."""
    value = _text(value, "logical path")
    path = PurePosixPath(value)
    if (path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value
            or str(path) != value or value == "."):
        raise SchemaError(f"invalid logical relative path: {value!r}")
    return value


def _vector(value: Any, size: int, label: str) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise SchemaError(f"{label} must have {size} components")
    for component in value:
        _number(component, label)


def _pose(value: Mapping, label: str) -> None:
    _vector(value["position"], 3, f"{label}.position")
    _vector(value["orientation"], 4, f"{label}.orientation")
    try:
        quaternion_xyzw(value["orientation"])
    except ValueError as exc:
        raise SchemaError(f"{label}: {exc}") from exc


def _schema(data: Mapping, expected: str) -> None:
    if data["schema"] != expected:
        raise SchemaError(f"expected {expected}, got {data['schema']!r}")
    # Checks nonfinite values and unsupported objects throughout all payloads.
    canonical_bytes(data)


def _task(value: Any) -> str:
    task = _closed(value, {"id", "version"}, {"sha256", "contract_id"}, "task")
    task_id = _text(task["id"], "task.id")
    if task_id not in TASK_ROLES:
        raise SchemaError(f"unsupported scene task: {task_id}")
    _text(task["version"], "task.version")
    if "sha256" in task:
        _sha(task["sha256"], "task.sha256")
    return task_id


def _embodiment(value: Any) -> None:
    value = _closed(value, {"id", "profile_sha256"},
                    {"asset_sha256", "version", "profile", "asset_id"}, "embodiment")
    _text(value["id"], "embodiment.id")
    _sha(value["profile_sha256"], "embodiment.profile_sha256")
    if "asset_sha256" in value:
        _sha(value["asset_sha256"], "embodiment.asset_sha256")


def validate_scene_spec(document: Mapping) -> dict:
    required = {
        "schema", "task", "embodiment", "split", "episode_seed", "seed_policy_version",
        "repetition", "candidate_index", "versions", "streams", "units", "frames",
        "entities", "role_bindings", "inventory", "initialization", "physics", "visual",
        "constraints",
    }
    optional = {"scene_spec_hash", "profile", "task_binding", "deduplication", "metadata"}
    data = _closed(document, required, optional, "SceneSpec")
    _schema(data, SCENE_SPEC_SCHEMA)
    task = _task(data["task"])
    _embodiment(data["embodiment"])
    if data["split"] not in {"train", "dev", "test"}:
        raise SchemaError("split must be train, dev or test")
    try:
        validate_seed(data["episode_seed"])
    except ValueError as exc:
        raise SchemaError(str(exc)) from exc
    if data["seed_policy_version"] != SEED_POLICY_VERSION:
        raise SchemaError("procedural SceneSpec requires explicit seed_policy_v2")
    for key in ("repetition", "candidate_index"):
        _uint(data[key], key)
    if data["units"] != UNITS:
        raise SchemaError("scene units must be metres, radians, Z-up and xyzw")
    versions = _closed(data["versions"], {"sampler", "compiler", "profile", "asset_catalog", "source"},
                       set(), "versions")
    for key, value in versions.items():
        if isinstance(value, str):
            _sha(value, f"versions.{key}")
        else:
            version = _closed(value, {"version", "sha256"}, set(), f"versions.{key}")
            _text(version["version"], f"versions.{key}.version")
            _sha(version["sha256"], f"versions.{key}.sha256")
    streams = _closed(data["streams"], set(STREAM_NAMES), set(), "streams")
    for key, value in streams.items():
        stream = _closed(value, {"seed", "algorithm", "version", "enabled"},
                         {"uint32_seed", "uint32_mapping"}, f"streams.{key}")
        try:
            validate_seed(stream["seed"])
        except ValueError as exc:
            raise SchemaError(f"streams.{key}: {exc}") from exc
        _text(stream["algorithm"], f"streams.{key}.algorithm")
        _text(stream["version"], f"streams.{key}.version")
        expected_seed = derive_stream_seed(
            task=task, embodiment=data.get("task_binding", {}).get("robot_assembly", {}).get(
                "world_sampling_robot", data["embodiment"]["id"]), split=data["split"],
            episode_seed=data["episode_seed"], repetition=data["repetition"],
            candidate_index=data["candidate_index"], stream_name=key)
        if stream["seed"] != expected_seed:
            raise SchemaError(f"streams.{key}.seed does not match its frozen v2 inputs")
        if stream["algorithm"] != RNG_ALGORITHM or stream["version"] != RNG_VERSION:
            raise SchemaError(f"streams.{key} uses an unsupported RNG algorithm/version")
        if not isinstance(stream["enabled"], bool):
            raise SchemaError(f"streams.{key}.enabled must be boolean")
        if ("uint32_seed" in stream) != ("uint32_mapping" in stream):
            raise SchemaError("32-bit seed mapping and value must both be declared")
        if "uint32_seed" in stream:
            if _uint(stream["uint32_seed"], "uint32_seed") >= 2**32:
                raise SchemaError("uint32 seed is out of range")
            _text(stream["uint32_mapping"], "uint32_mapping")
            if (stream["uint32_mapping"] != "fede.eal.uint64_to_uint32.sha256.v1"
                    or stream["uint32_seed"] != seed32(stream["seed"])):
                raise SchemaError("incorrect declared uint32 seed mapping")
    frames = _object(data["frames"], "frames")
    if "world" in frames:
        raise SchemaError("world is implicit and cannot be overridden")
    for frame_id, value in frames.items():
        _text(frame_id, "frame id")
        frame = _closed(value, {"parent_frame", "position", "orientation"}, set(), "frame")
        _pose(frame, f"frame.{frame_id}")
        _text(frame["parent_frame"], "parent_frame")
    for frame_id in frames:
        try:
            resolve_frame(frames, frame_id)
        except ValueError as exc:
            raise SchemaError(str(exc)) from exc
    entities = data["entities"]
    if not isinstance(entities, list) or not entities:
        raise SchemaError("entities must be a nonempty array")
    by_id = {}
    prim_paths = set()
    for value in entities:
        entity = _closed(value, {"entity_id", "task_role", "asset_id", "asset_sha256",
                                 "parent_frame", "position", "orientation", "geometry", "physics"},
                         {"asset_version", "scale", "material", "semantic_class", "prim_path",
                          "functional_geometry", "active", "barcode", "metadata"}, "entity")
        entity_id = _text(entity["entity_id"], "entity_id")
        if entity_id in by_id:
            raise SchemaError(f"duplicate physical entity_id: {entity_id}")
        by_id[entity_id] = entity
        if entity["task_role"] not in TASK_ROLES[task]:
            raise SchemaError(f"unknown {task} task_role: {entity['task_role']!r}")
        _text(entity["asset_id"], "asset_id")
        _sha(entity["asset_sha256"], "asset_sha256")
        if entity["parent_frame"] != "world" and entity["parent_frame"] not in frames:
            raise SchemaError(f"entity {entity_id} references unknown frame")
        _pose(entity, entity_id)
        if "scale" in entity:
            _vector(entity["scale"], 3, "scale")
            if min(entity["scale"]) <= 0:
                raise SchemaError("scale must be positive")
        if "active" in entity and entity["active"] is not True:
            raise SchemaError("inactive entities must be absent from the active entity registry")
        if "prim_path" in entity:
            prim = _text(entity["prim_path"], "prim_path")
            if not prim.startswith("/") or prim in prim_paths:
                raise SchemaError("prim_path must be absolute and unique")
            prim_paths.add(prim)
        _object(entity["geometry"], "entity.geometry")
        physics = _object(entity["physics"], "entity.physics")
        if not isinstance(physics.get("dynamic"), bool):
            raise SchemaError("entity.physics.dynamic must be declared boolean")
        if physics["dynamic"] and _number(physics.get("mass_kg"), "mass_kg", minimum=0) == 0:
            raise SchemaError("dynamic entities require positive mass_kg")
        for parameter in ("friction", "static_friction", "dynamic_friction", "restitution"):
            if parameter in physics:
                _number(physics[parameter], parameter, minimum=0)
        if physics.get("restitution", 0) > 1:
            raise SchemaError("restitution exceeds one")
    bindings = _object(data["role_bindings"], "role_bindings")
    if set(bindings) - BINDING_ROLES[task]:
        raise SchemaError(f"unknown role bindings: {sorted(set(bindings) - BINDING_ROLES[task])}")
    if REQUIRED_BINDINGS[task] - bindings.keys():
        raise SchemaError(f"missing required roles: {sorted(REQUIRED_BINDINGS[task] - bindings.keys())}")
    for role, identities in bindings.items():
        if (not isinstance(identities, list)
                or any(not isinstance(identity, str) for identity in identities)
                or len(identities) != len(set(identities))):
            raise SchemaError(f"role {role} requires unique entity IDs")
        if role in REQUIRED_BINDINGS[task] and not identities:
            raise SchemaError(f"required role {role} cannot be empty")
        if any(identity not in by_id for identity in identities):
            raise SchemaError(f"role {role} references unknown physical entity")
    if task == "tote_exchange" and set(bindings["loaded_tote"]) & set(bindings["spare_totes"]):
        raise SchemaError("loaded and spare tote roles must be distinct physical entities")
    role_types = {
        "supply_fixture": "supply_fixture", "task_parcels": "parcel", "conveyor": "conveyor",
        "scanner": "scanner", "reject_region": "reject_region", "target_slot": "target_slot",
        "loaded_tote": "tote", "target_goods": "goods", "old_tote_destination": "destination",
        "spare_totes": "tote", "terminal": "terminal", "robot": "robot",
    }
    for role, expected in role_types.items():
        if any(by_id[identity]["task_role"] != expected for identity in bindings.get(role, [])):
            raise SchemaError(f"role binding {role} points to the wrong entity type")
    inventory = _closed(data["inventory"], {"owners", "target_entity_ids", "barcodes"},
                        {"transaction_goal", "order", "metadata"}, "inventory")
    owners = _object(inventory["owners"], "inventory.owners")
    for child, owner in owners.items():
        if child not in by_id or owner not in by_id or child == owner:
            raise SchemaError("inventory ownership references unknown or identical entities")
        if task == "tote_exchange" and (by_id[child]["task_role"] != "goods"
                                       or by_id[owner]["task_role"] != "tote"):
            raise SchemaError("tote inventory must assign goods to physical totes")
        seen, current = {child}, owner
        while current in owners:
            if current in seen:
                raise SchemaError("cyclic inventory ownership")
            seen.add(current)
            current = owners[current]
    targets = inventory["target_entity_ids"]
    if (not isinstance(targets, list) or not targets
            or any(not isinstance(target, str) for target in targets)
            or len(targets) != len(set(targets))
            or any(target not in by_id for target in targets)):
        raise SchemaError("inventory targets must be unique existing entities")
    expected_targets = bindings["target_goods" if task == "tote_exchange" else "task_parcels"]
    if set(targets) != set(expected_targets):
        raise SchemaError("inventory targets do not match task role bindings")
    if task == "tote_exchange" and any(owners.get(target) not in bindings["loaded_tote"] for target in targets):
        raise SchemaError("target goods must belong to the selected loaded tote")
    barcodes = _object(inventory["barcodes"], "inventory.barcodes")
    for identity, barcode in barcodes.items():
        if identity not in by_id:
            raise SchemaError("barcode references unknown physical entity")
        _text(barcode, "barcode")
    if len(set(barcodes.values())) != len(barcodes):
        raise SchemaError("physical barcode identities must be unique")
    for key in ("initialization", "physics", "visual", "constraints"):
        _object(data[key], key)
        if not data[key]:
            raise SchemaError(f"{key} cannot be empty")
    if "scene_spec_hash" in data and _sha(data["scene_spec_hash"], "scene_spec_hash") != scene_spec_hash(data):
        raise SchemaError("scene_spec_hash mismatch")
    return copy.deepcopy(data)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def scene_spec_hash(spec: Mapping) -> str:
    """Hash sampling inputs; output metadata and the self-hash are excluded."""
    return sha256({key: value for key, value in spec.items()
                   if key not in {"scene_spec_hash", "metadata"}})


def scene_content_hash(files: Mapping[str, str]) -> str:
    if not isinstance(files, Mapping) or not files:
        raise SchemaError("scene content files must be a nonempty object")
    checked = {logical_path(path): _sha(digest, f"file {path}") for path, digest in files.items()}
    return sha256(checked)


def initialization_spec_hash(initialization: Mapping) -> str:
    return sha256(_object(initialization, "initialization"))


def episode_spec_hash(inputs: Mapping) -> str:
    required = {"task", "grader", "scene_content_hash", "initialization_spec_hash", "robot",
                "sensors", "controller", "physics", "observation_contract", "action_contract"}
    payload = _closed(inputs, required, set(), "episode inputs")
    for key in ("scene_content_hash", "initialization_spec_hash"):
        _sha(payload[key], key)
    return sha256(payload)


def episode_key(episode_spec_hash: str, *, split: str, repetition: int = 0) -> str:
    _sha(episode_spec_hash, "episode_spec_hash")
    if split not in {"train", "dev", "test"}:
        raise SchemaError("split must be train, dev or test")
    _uint(repetition, "repetition")
    return sha256({"episode_spec_hash": episode_spec_hash, "split": split, "repetition": repetition})


def validate_scene_manifest(document: Mapping) -> dict:
    required = {"schema", "scene_spec_hash", "scene_content_hash", "initialization_spec_hash",
                "task", "embodiment", "root_usd", "files", "entities", "sidecars",
                "dependencies", "units", "bindings", "scene_spec_path"}
    optional = {"source_manifest", "parent_scene_content_hash", "metadata"}
    data = _closed(document, required, optional, "SceneManifest")
    _schema(data, SCENE_MANIFEST_SCHEMA)
    _task(data["task"])
    _embodiment(data["embodiment"])
    for key in ("scene_spec_hash", "scene_content_hash", "initialization_spec_hash"):
        _sha(data[key], key)
    if data["units"] != UNITS:
        raise SchemaError("manifest units must be metres, radians, Z-up and xyzw")
    files = _object(data["files"], "files")
    if scene_content_hash(files) != data["scene_content_hash"]:
        raise SchemaError("scene_content_hash mismatch")
    # These lifecycle records cannot be content-addressed inside the scene: doing
    # so either creates self-reference or changes identity after qualification.
    reserved = {"scene_manifest.json", "qualification.json", "initial_state.json",
                "FINALIZED", "file_manifest.json", "manifest.sha256", "actions.jsonl",
                "observations.jsonl", "events.jsonl", "generation_attempt.json"}
    if reserved & set(files):
        raise SchemaError(f"scene files include lifecycle records: {sorted(reserved & set(files))}")
    if logical_path(data["root_usd"]) not in files:
        raise SchemaError("root_usd is missing from the content closure")
    sidecars = _object(data["sidecars"], "sidecars")
    for name, path in sidecars.items():
        _text(name, "sidecar name")
        if logical_path(path) not in files:
            raise SchemaError(f"sidecar {name} missing from content closure")
    if "scene_spec_path" in data and logical_path(data["scene_spec_path"]) not in files:
        raise SchemaError("scene_spec_path missing from content closure")
    if "parent_scene_content_hash" in data:
        _sha(data["parent_scene_content_hash"], "parent_scene_content_hash")
    dependencies = data["dependencies"]
    if not isinstance(dependencies, list):
        raise SchemaError("dependencies must be an array")
    dependency_paths = set()
    for dependency in dependencies:
        dependency = _closed(dependency, {"logical_path", "sha256", "kind"},
                             {"source_path", "parent_paths", "license", "asset_id",
                              "version", "storage_commitment"}, "dependency")
        path = logical_path(dependency["logical_path"])
        _text(dependency["kind"], "dependency.kind")
        if path in dependency_paths:
            raise SchemaError(f"duplicate dependency: {path}")
        dependency_paths.add(path)
        if path not in files or _sha(dependency["sha256"], "dependency.sha256") != files[path]:
            raise SchemaError(f"dependency missing or inconsistent in closure: {path}")
        for parent in dependency.get("parent_paths", []):
            if logical_path(parent) not in files:
                raise SchemaError(f"dependency has unknown parent: {parent}")
    if not isinstance(data["entities"], list) or not data["entities"]:
        raise SchemaError("manifest.entities must be a nonempty measured entity array")
    entity_ids, prim_paths = set(), set()
    for entity in data["entities"]:
        entity = _object(entity, "manifest entity")
        identity = _text(entity.get("entity_id"), "entity_id")
        prim = _text(entity.get("prim_path"), "prim_path")
        if identity in entity_ids or prim in prim_paths or not prim.startswith("/"):
            raise SchemaError("manifest physical IDs and absolute prim paths must be unique")
        entity_ids.add(identity)
        prim_paths.add(prim)
        if "position" in entity or "orientation" in entity:
            if not {"position", "orientation"} <= entity.keys():
                raise SchemaError("manifest entity pose requires position and orientation")
            _pose(entity, identity)
    _object(data["bindings"], "bindings")
    return copy.deepcopy(data)


def verify_manifest_files(document: Mapping, root: str | Path,
                          resolver: Mapping[str, str | Path] | None = None) -> dict:
    """Verify every indexed byte; relocation is explicit and hash constrained.

    Resolver keys are logical paths, not filenames.  A changed file cannot be
    accepted because it happens to have the same basename. Package-local links
    are rejected, including links in parent directories below ``root``.
    """
    manifest = validate_scene_manifest(document)
    if manifest.get("metadata", {}).get("scene_mode") == "static":
        from .static import verify_static_manifest_files
        return verify_static_manifest_files(manifest, root, resolver)
    # Entry-point aliases are outside the content-file map. Restrict them before
    # reading any payload so changing an alias cannot reuse an existing identity.
    for field, expected in (("root_usd", "scene.usda"),
                            ("scene_spec_path", "scene_spec.json")):
        if manifest[field] != expected:
            raise SchemaError(f"procedural {field} must be {expected}")
    root = Path(root).resolve()
    resolver = dict(resolver or {})
    unknown = resolver.keys() - manifest["files"].keys()
    if unknown:
        raise SchemaError(f"resolver has unknown logical paths: {sorted(unknown)}")
    size = 0
    resolved = {}
    for relative, expected in manifest["files"].items():
        if relative in resolver:
            path = Path(resolver[relative])
        else:
            path = root / relative
            current = root
            for part in PurePosixPath(relative).parts:
                current = current / part
                if current.is_symlink():
                    raise SchemaError(f"package symlink is forbidden: {relative}")
            if not path.resolve().is_relative_to(root):
                raise SchemaError(f"package path escapes root: {relative}")
        if not path.is_file():
            raise SchemaError(f"missing scene dependency: {relative}")
        if file_sha256(path) != expected:
            raise SchemaError(f"scene dependency hash mismatch: {relative}")
        size += path.stat().st_size
        resolved[relative] = path
    spec = validate_scene_spec(json.loads(resolved[manifest["scene_spec_path"]].read_text(encoding="utf-8")))
    if scene_spec_hash(spec) != manifest["scene_spec_hash"]:
        raise SchemaError("manifest SceneSpec identity mismatch")
    if initialization_spec_hash(spec["initialization"]) != manifest["initialization_spec_hash"]:
        raise SchemaError("manifest initialization identity mismatch")
    for key in ("task", "embodiment", "units"):
        if spec[key] != manifest[key]:
            raise SchemaError(f"manifest {key} binding differs from SceneSpec")
    # Native packages are identified by a hash-bound spec field, never by an
    # editable manifest metadata flag. Minimal standalone contract fixtures do
    # not claim this materialized native-package contract.
    if "native_manifest" in spec.get("task_binding", {}):
        sidecars = {name: name + ".json" for name in (
            "scene_geometry", "camera_calibration", "map_geometry", "initialization")}
        sidecars["native_manifest"] = ("manifest.json" if spec["task"]["id"] ==
                                      "tote_exchange" else "isaac_manifest.json")
        # Explicit capture of this authoring helper identifies the new static
        # startup contract. Earlier immutable packages did not declare it.
        initial_state_source = ("assets/real2sim/logistics_sorting_benchmark/src/"
                                "logistics_benchmark/runtime/backends/isaac_initial_state.py")
        if (spec["embodiment"]["id"] == "g1_dex3"
                and initial_state_source in spec["task_binding"].get("source_files", {})):
            sidecars["native_initial_joint_state"] = "native_initial_joint_state.json"
        frozen_native = spec["task_binding"]["native_manifest"]
        if frozen_native.get("mass_provenance", {}).get("schema") == "fede.eal.tote_mass_provenance.v1":
            sidecars["inventory_mass_readback"] = "inventory_mass_readback.json"
            captured_native = json.loads(resolved[sidecars["native_manifest"]].read_text())
            if (captured_native.get("mass_provenance") != frozen_native["mass_provenance"]
                    or captured_native.get("source_template_provenance") != frozen_native.get("source_template_provenance")):
                raise SchemaError("native mass metadata differs from frozen final inventory")
            fields = ("id", "prim_path", "mass_kg", "belongs_to", "expected_product_ids", "initially_spilled")
            for collection in ("bins", "products", "inventory_products"):
                expected = [{key: item[key] for key in fields if key in item}
                            for item in frozen_native.get(collection, [])]
                actual = [{key: item[key] for key in fields if key in item}
                          for item in captured_native.get(collection, [])]
                if expected != actual:
                    raise SchemaError("native mass/ownership bindings differ from frozen inventory: " + collection)
        # During compilation the structural audit is not yet written; once its
        # bytes exist, its canonical entry is mandatory, including on cache hits.
        if "fidelity/audit.json" in resolved:
            sidecars["fidelity"] = "fidelity/audit.json"
        if manifest["sidecars"] != sidecars:
            raise SchemaError("procedural sidecars differ from canonical package entries")
        baseline = "source_baseline.usda"
        if (manifest.get("metadata", {}).get("source_baseline_ref") != baseline
                or baseline not in resolved):
            raise SchemaError("procedural source_baseline_ref must be source_baseline.usda")
        if manifest["bindings"] != spec["role_bindings"]:
            raise SchemaError("manifest role bindings differ from SceneSpec")
        geometry = json.loads(resolved["scene_geometry.json"].read_text(encoding="utf-8"))
        for field in ("entities", "bindings", "units"):
            if geometry.get(field) != manifest[field]:
                raise SchemaError(f"manifest {field} differs from frozen scene_geometry")
        if json.loads(resolved["initialization.json"].read_text(encoding="utf-8")) != spec["initialization"]:
            raise SchemaError("procedural initialization sidecar differs from SceneSpec")
    return {"status": "passed", "files_checked": len(manifest["files"]),
            "bytes_checked": size, "scene_content_hash": manifest["scene_content_hash"]}


def make_qualification(manifest: Mapping, *, qualification: str = "diagnostic",
                       versions: Mapping | None = None) -> dict:
    """Construct a pending receipt; this helper never grants qualification."""
    return {
        "schema": QUALIFICATION_SCHEMA,
        **{key: manifest[key] for key in (
            "scene_content_hash", "scene_spec_hash", "initialization_spec_hash")},
        "qualification": qualification, "status": "pending",
        "levels": {name: {"status": "not_run", "checks": [], "measurements": {},
                          "evidence_refs": []} for name in ("V0", "V1", "V2", "V3")},
        "versions": copy.deepcopy(dict(versions or {})), "privileged_inputs_used": [],
        "initial_state_digest": None, "cold_start": None, "witness": None,
        "evidence": {}, "failure_class": None, "timings": {},
    }


def validate_qualification(document: Mapping) -> dict:
    required = {"schema", "scene_content_hash", "scene_spec_hash", "initialization_spec_hash",
                "qualification", "status", "levels", "versions", "privileged_inputs_used",
                "initial_state_digest", "cold_start", "witness", "evidence", "failure_class", "timings"}
    data = _closed(document, required, {"qualification_sha256", "metadata"}, "SceneQualification")
    _schema(data, QUALIFICATION_SCHEMA)
    for key in ("scene_content_hash", "scene_spec_hash", "initialization_spec_hash"):
        _sha(data[key], key)
    if data["qualification"] not in {"diagnostic", "certified"}:
        raise SchemaError("qualification must be diagnostic or certified")
    if data["status"] not in {"passed", "failed", "pending"}:
        raise SchemaError("invalid qualification status")
    if data["failure_class"] is not None and data["failure_class"] not in FAILURE_CLASSES:
        raise SchemaError("invalid qualification failure_class")
    if data["status"] == "passed" and data["failure_class"] is not None:
        raise SchemaError("passed qualification cannot have a failure class")
    evidence = _object(data["evidence"], "evidence")
    for path, digest in evidence.items():
        logical_path(path)
        _sha(digest, f"evidence {path}")

    def require_ref(ref: Any) -> None:
        if logical_path(ref) not in evidence:
            raise SchemaError(f"qualification reference lacks evidence hash: {ref}")

    levels = _closed(data["levels"], {"V0", "V1", "V2", "V3"}, set(), "levels")
    for name, level in levels.items():
        level = _closed(level, {"status", "checks", "measurements", "evidence_refs"},
                        {"reason", "failure_class", "elapsed_s"}, name)
        if level["status"] not in {"passed", "failed", "unknown", "not_run"}:
            raise SchemaError(f"invalid {name} status")
        if not isinstance(level["checks"], list) or not isinstance(level["evidence_refs"], list):
            raise SchemaError(f"{name} checks and evidence_refs must be arrays")
        _object(level["measurements"], f"{name}.measurements")
        for reference in level["evidence_refs"]:
            require_ref(reference)
    versions = _object(data["versions"], "versions")
    for name, digest in versions.items():
        _text(name, "version name")
        _sha(digest, f"versions.{name}")
    if (not isinstance(data["privileged_inputs_used"], list)
            or any(not isinstance(value, str) or not value for value in data["privileged_inputs_used"])):
        raise SchemaError("privileged_inputs_used must be a list of declared input names")
    if data["initial_state_digest"] is not None:
        _sha(data["initial_state_digest"], "initial_state_digest")
    cold = data["cold_start"]
    if cold is not None:
        cold = _closed(cold, {"status", "comparison_tier", "process_mode", "evidence_ref"},
                       {"measurements", "tolerances"}, "cold_start")
        if cold["status"] not in {"passed", "failed"}:
            raise SchemaError("invalid cold_start status")
        if cold["comparison_tier"] != "T1_state_tolerance":
            raise SchemaError("cold initialization requires a frozen T1 comparison")
        if cold["process_mode"] not in {"same_process", "independent_process"}:
            raise SchemaError("cold_start must declare process mode")
        require_ref(cold["evidence_ref"])
    witness = data["witness"]
    if witness is not None:
        witness = _closed(witness, {"task_success", "native_execution", "attempt_ref", "actions_ref",
                                   "observations_ref", "events_ref", "media_refs"},
                          {"valid_for_metrics", "scope"}, "witness")
        if not isinstance(witness["task_success"], bool) or not isinstance(witness["native_execution"], bool):
            raise SchemaError("witness success and native_execution must be booleans")
        if witness.get("valid_for_metrics", False) is not False:
            raise SchemaError("reference qualification cannot count toward policy metrics")
        for key in ("attempt_ref", "actions_ref", "observations_ref", "events_ref"):
            require_ref(witness[key])
        if not isinstance(witness["media_refs"], list):
            raise SchemaError("witness.media_refs must be an array")
        for reference in witness["media_refs"]:
            require_ref(reference)
    for name, elapsed in _object(data["timings"], "timings").items():
        _number(elapsed, f"timings.{name}", minimum=0)
    if data["status"] == "passed":
        if levels["V0"]["status"] != "passed":
            raise SchemaError("qualification requires passed V0")
        if levels["V1"]["status"] not in {"passed", "unknown"}:
            raise SchemaError("diagnostic qualification requires checked V1, which may remain unknown")
        if data["qualification"] == "certified":
            if any(level["status"] != "passed" for level in levels.values()):
                raise SchemaError("certification requires passed V0–V3")
            if not witness or not witness["native_execution"] or not witness["task_success"]:
                raise SchemaError("certification requires a successful native full-task witness")
            if not witness["media_refs"] or not levels["V2"]["evidence_refs"] or not levels["V3"]["evidence_refs"]:
                raise SchemaError("certification requires native initialization, witness and media evidence")
            if not cold or cold["status"] != "passed" or not data["initial_state_digest"]:
                raise SchemaError("certification requires measured state and passed cold initialization")
            if CERTIFICATION_VERSION_KEYS - versions.keys():
                raise SchemaError(f"missing certification versions: {sorted(CERTIFICATION_VERSION_KEYS - versions.keys())}")
    if "qualification_sha256" in data:
        expected = sha256({key: value for key, value in data.items() if key != "qualification_sha256"})
        if _sha(data["qualification_sha256"], "qualification_sha256") != expected:
            raise SchemaError("qualification_sha256 mismatch")
    return copy.deepcopy(data)


def qualification_cache_key(manifest: Mapping, versions: Mapping) -> str:
    """Cache identity covers native inputs; evidence bytes are not cache inputs."""
    for key in CERTIFICATION_VERSION_KEYS:
        _sha(versions.get(key), f"versions.{key}")
    return sha256({"scene_content_hash": _sha(manifest["scene_content_hash"], "scene_content_hash"),
                   "initialization_spec_hash": _sha(manifest["initialization_spec_hash"], "initialization_spec_hash"),
                   "scene_spec_hash": _sha(manifest["scene_spec_hash"], "scene_spec_hash"),
                   "versions": dict(versions)})


def make_generation_attempt(request_id: str, episode_seed: int, candidate_index: int,
                            *, qualification: str = "certified") -> dict:
    return {"schema": GENERATION_ATTEMPT_SCHEMA, "request_id": request_id,
            "episode_seed": episode_seed, "candidate_index": candidate_index,
            "scene_spec_hash": None, "scene_content_hash": None, "status": "pending",
            "qualification": qualification, "failure_class": None, "stage": "sampling",
            "reason": "", "elapsed_s": 0.0, "level_results": {}, "refs": {}}


def validate_generation_attempt(document: Mapping) -> dict:
    required = {"schema", "request_id", "episode_seed", "candidate_index", "scene_spec_hash",
                "scene_content_hash", "status", "qualification", "failure_class", "stage",
                "reason", "elapsed_s", "level_results", "refs"}
    data = _closed(document, required, {"metadata"}, "SceneGenerationAttempt")
    _schema(data, GENERATION_ATTEMPT_SCHEMA)
    _text(data["request_id"], "request_id")
    try:
        validate_seed(data["episode_seed"])
    except ValueError as exc:
        raise SchemaError(str(exc)) from exc
    _uint(data["candidate_index"], "candidate_index")
    for key in ("scene_spec_hash", "scene_content_hash"):
        if data[key] is not None:
            _sha(data[key], key)
    if data["status"] not in {"accepted", "rejected", "error", "pending"}:
        raise SchemaError("invalid generation attempt status")
    if data["qualification"] not in {"certified", "diagnostic"}:
        raise SchemaError("invalid generation attempt qualification mode")
    if data["failure_class"] is not None and data["failure_class"] not in FAILURE_CLASSES:
        raise SchemaError("invalid generation failure_class")
    if data["stage"] not in {"sampling", "compile", "V0", "V1", "V2", "V3"}:
        raise SchemaError("invalid generation stage")
    if not isinstance(data["reason"], str):
        raise SchemaError("generation reason must be a string")
    _number(data["elapsed_s"], "elapsed_s", minimum=0)
    _object(data["level_results"], "level_results")
    for name, reference in _object(data["refs"], "refs").items():
        _text(name, "reference name")
        logical_path(reference)
    if data["status"] in {"rejected", "error"} and (not data["failure_class"] or not data["reason"]):
        raise SchemaError("rejected/error candidates require a classified reason")
    if data["status"] == "accepted":
        if data["failure_class"] is not None or not data["scene_content_hash"] or not data["scene_spec_hash"]:
            raise SchemaError("accepted candidate requires content/spec hashes and no failure")
        if not {"scene_manifest", "qualification"} <= data["refs"].keys():
            raise SchemaError("accepted candidate requires manifest and qualification references")
    return copy.deepcopy(data)


class _Document:
    """Small immutable-by-copy facade for callers that prefer named contracts."""
    validator = staticmethod(lambda data: data)

    def __init__(self, document: Mapping):
        self._document = self.validator(document)

    @classmethod
    def from_dict(cls, document: Mapping):
        return cls(document)

    def to_dict(self) -> dict:
        return copy.deepcopy(self._document)


class SceneSpec(_Document):
    schema = SCENE_SPEC_SCHEMA
    validator = staticmethod(validate_scene_spec)


class SceneManifest(_Document):
    schema = SCENE_MANIFEST_SCHEMA
    validator = staticmethod(validate_scene_manifest)


class SceneQualification(_Document):
    schema = QUALIFICATION_SCHEMA
    validator = staticmethod(validate_qualification)


class SceneGenerationAttempt(_Document):
    schema = GENERATION_ATTEMPT_SCHEMA
    validator = staticmethod(validate_generation_attempt)


def read_scene_document(path: str | Path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    validators = {SCENE_SPEC_SCHEMA: validate_scene_spec, SCENE_MANIFEST_SCHEMA: validate_scene_manifest,
                  QUALIFICATION_SCHEMA: validate_qualification,
                  GENERATION_ATTEMPT_SCHEMA: validate_generation_attempt}
    schema = document.get("schema") if isinstance(document, dict) else None
    if schema not in validators:
        raise SchemaError(f"unknown scene schema: {schema!r}")
    return validators[schema](document)
