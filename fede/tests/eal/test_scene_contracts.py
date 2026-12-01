from __future__ import annotations

import copy
import json
import math

import pytest

from fede.eal.scenes.contracts import (
    CERTIFICATION_VERSION_KEYS,
    UNITS,
    SceneSpec,
    episode_key,
    episode_spec_hash,
    file_sha256,
    initialization_spec_hash,
    make_generation_attempt,
    make_qualification,
    qualification_cache_key,
    scene_content_hash,
    scene_spec_hash,
    validate_generation_attempt,
    validate_qualification,
    validate_scene_manifest,
    validate_scene_spec,
    verify_manifest_files,
)
from fede.eal.scenes.geometry import (
    box_corners,
    compose_transform,
    contains_points,
    entirely_beyond_plane,
    inverse_transform_point,
    transform_point,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
    yaw_quaternion,
)
from fede.eal.scenes.random import named_streams
from fede.eal.schema import SchemaError, sha256


@pytest.fixture
def scene_spec():
    identity = {"task": "logistics_sorting", "embodiment": "g1_dex3", "split": "dev", "episode_seed": 23001}
    entities = []
    for name, role in (("supply", "supply_fixture"), ("parcel", "parcel"),
                       ("belt", "conveyor"), ("scanner", "scanner")):
        entities.append({"entity_id": name, "task_role": role, "asset_id": name,
                             "asset_sha256": sha256(name), "parent_frame": "station",
                             "position": [0., 0., 0.], "orientation": [0., 0., 0., 1.],
                             "geometry": {"size": [1., .4, .1]},
                             "physics": {"dynamic": role == "parcel", "mass_kg": 1.}})
    return {"schema": "fede.eal.scene_spec.v1", "task": {"id": identity["task"], "version": "v2"},
                "embodiment": {"id": identity["embodiment"], "profile_sha256": sha256("robot")},
                "split": "dev", "episode_seed": 23001, "seed_policy_version": "seed_policy_v2",
                "repetition": 0, "candidate_index": 0, "versions": {name: sha256(name) for name in (
                    "sampler", "compiler", "profile", "asset_catalog", "source")},
                "streams": named_streams(**identity), "units": UNITS.copy(),
                "frames": {"station": {"parent_frame": "world", "position": [1., 2., 0.],
                                    "orientation": yaw_quaternion(.4)}}, "entities": entities,
                "role_bindings": {"supply_fixture": ["supply"], "task_parcels": ["parcel"],
                               "conveyor": ["belt"], "scanner": ["scanner"]},
                "inventory": {"owners": {"parcel": "supply"}, "target_entity_ids": ["parcel"],
                           "barcodes": {"parcel": "P0001"}},
                "initialization": {"settle_ticks": 240, "robot": {"position": [0, 0, 0]}},
                "physics": {"dt": 1/120}, "visual": {"map_permission": "private"},
                "constraints": {"max_support_height": 1.0}}


@pytest.fixture
def manifest(tmp_path, scene_spec):
    for name, payload in (("scene.usda", b"root stage"), ("child.usda", b"child stage"),
                          ("texture.png", b"texture bytes"), ("collision.mesh", b"collision"),
                          ("labels.json", b"{}")):
        (tmp_path / name).write_bytes(payload)
    (tmp_path / "scene_spec.json").write_text(json.dumps(scene_spec))
    files = {path.name: file_sha256(path) for path in tmp_path.iterdir()}
    return {"schema": "fede.eal.scene_manifest.v1", "scene_spec_hash": scene_spec_hash(scene_spec),
                "initialization_spec_hash": initialization_spec_hash(scene_spec["initialization"]),
                "scene_content_hash": scene_content_hash(files), "files": files, "root_usd": "scene.usda",
                "scene_spec_path": "scene_spec.json",
                "task": scene_spec["task"], "embodiment": scene_spec["embodiment"], "units": UNITS.copy(),
                "entities": [{"entity_id": "parcel", "prim_path": "/World/Parcel"}],
                "sidecars": {"labels": "labels.json"}, "bindings": {},
                "dependencies": [{"logical_path": name, "sha256": files[name], "kind": "asset"}
                              for name in ("child.usda", "texture.png", "collision.mesh")]}


def test_spec_contract_copy_and_stable_hash(scene_spec):
    contract = SceneSpec(scene_spec)
    result = contract.to_dict()
    result["entities"][0]["position"][0] = 999
    assert contract.to_dict() == scene_spec
    assert scene_spec_hash(scene_spec) == scene_spec_hash({**scene_spec,
        "metadata": {"output_path": "/different/output", "created_at": "later"}})
    signed = {**scene_spec, "scene_spec_hash": scene_spec_hash(scene_spec)}
    validate_scene_spec(signed)
    signed["initialization"] = {"settle_ticks": 7}
    with pytest.raises(SchemaError, match="scene_spec_hash mismatch"):
        validate_scene_spec(signed)


@pytest.mark.parametrize("mutation", [
    lambda s: s.update(outcome="success"),
    lambda s: s["entities"].append(copy.deepcopy(s["entities"][0])),
    lambda s: s["entities"][0].update(task_role="made_up_role"),
    lambda s: s["entities"][1]["physics"].update(mass_kg=0),
    lambda s: s["role_bindings"].update(task_parcels=["missing"]),
    lambda s: s["inventory"]["owners"].update(parcel="missing"),
    lambda s: s["entities"][0].update(active=False),
    lambda s: s["entities"][0].update(orientation=[0, 0, 0, 0]),
    lambda s: s["frames"]["station"].update(parent_frame="station"),
    lambda s: s["streams"]["appearance"].update(seed=9),
    lambda s: s["units"].update(quaternion="wxyz"),
    lambda s: s["physics"].update(friction=float("nan")),
])
def test_spec_rejects_identity_physics_and_reference_corruption(scene_spec, mutation):
    mutation(scene_spec)
    with pytest.raises(SchemaError):
        validate_scene_spec(scene_spec)


@pytest.mark.parametrize("name", ["scene.usda", "child.usda", "texture.png", "collision.mesh", "labels.json"])
def test_closure_catches_every_asset_kind(manifest, tmp_path, name):
    assert verify_manifest_files(manifest, tmp_path)["files_checked"] == 6
    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(SchemaError, match="hash mismatch"):
        verify_manifest_files(manifest, tmp_path)


def test_explicit_hash_checked_relocation_and_symlink_rejection(manifest, tmp_path):
    old = tmp_path / "child.usda"
    relocated = tmp_path / "new_location.usda"
    old.rename(relocated)
    verify_manifest_files(manifest, tmp_path, {"child.usda": relocated})
    old.symlink_to(relocated)
    with pytest.raises(SchemaError, match="symlink"):
        verify_manifest_files(manifest, tmp_path)
    relocated.write_bytes(b"same name but new bytes")
    with pytest.raises(SchemaError, match="hash mismatch"):
        verify_manifest_files(manifest, tmp_path, {"child.usda": relocated})


def test_content_hash_does_not_authorize_a_different_entrypoint(manifest, tmp_path):
    original_hash = manifest["scene_content_hash"]
    for field, alternate in (("root_usd", "child.usda"),
                             ("scene_spec_path", "labels.json")):
        changed = copy.deepcopy(manifest)
        changed[field] = alternate
        # Both aliases already belong to the closure; byte hashes alone pass.
        validate_scene_manifest(changed)
        assert changed["scene_content_hash"] == original_hash
        with pytest.raises(SchemaError, match=f"procedural {field}"):
            verify_manifest_files(changed, tmp_path)


@pytest.mark.parametrize("mutation,reason", [
    (lambda m: m["sidecars"].update(native_manifest="labels.json"), "sidecars"),
    (lambda m: m["sidecars"].update(initialization="labels.json"), "sidecars"),
    (lambda m: m["sidecars"].update(fidelity="labels.json"), "sidecars"),
    (lambda m: m["sidecars"].pop("fidelity"), "sidecars"),
    (lambda m: m["metadata"].update(source_baseline_ref="scene.usda"), "source_baseline"),
    (lambda m: m.pop("metadata"), "source_baseline"),
    (lambda m: m["entities"][0].update(prim_path="/World/Other"), "scene_geometry"),
    (lambda m: m["bindings"].update(task_parcels=["supply"]), "role bindings"),
])
def test_native_package_metadata_cannot_redirect_frozen_content(
        manifest, scene_spec, tmp_path, mutation, reason):
    scene_spec["task_binding"] = {"native_manifest": {}}
    manifest["scene_spec_hash"] = scene_spec_hash(scene_spec)
    manifest["bindings"] = copy.deepcopy(scene_spec["role_bindings"])
    manifest["metadata"] = {"source_baseline_ref": "source_baseline.usda"}
    sidecars = {name: name + ".json" for name in (
        "scene_geometry", "camera_calibration", "map_geometry", "initialization")}
    sidecars.update(native_manifest="isaac_manifest.json", fidelity="fidelity/audit.json")
    manifest["sidecars"] = sidecars
    payloads = {name: {} for name in sidecars.values()}
    payloads.update({
        "scene_spec.json": scene_spec,
        "initialization.json": scene_spec["initialization"],
        "scene_geometry.json": {key: manifest[key] for key in ("entities", "bindings", "units")},
    })
    for relative, payload in payloads.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
        manifest["files"][relative] = file_sha256(path)
    (tmp_path / "source_baseline.usda").write_bytes(b"captured baseline")
    manifest["files"]["source_baseline.usda"] = file_sha256(tmp_path / "source_baseline.usda")
    manifest["scene_content_hash"] = scene_content_hash(manifest["files"])
    verify_manifest_files(manifest, tmp_path)
    original_hash = manifest["scene_content_hash"]
    mutation(manifest)
    validate_scene_manifest(manifest)
    assert manifest["scene_content_hash"] == original_hash
    with pytest.raises(SchemaError, match=reason):
        verify_manifest_files(manifest, tmp_path)


def test_content_identity_rejects_qualification_self_reference_and_paths(manifest):
    manifest["files"]["scene_manifest.json"] = sha256("self")
    manifest["scene_content_hash"] = scene_content_hash(manifest["files"])
    with pytest.raises(SchemaError, match="lifecycle"):
        validate_scene_manifest(manifest)
    for path in ("../asset", "/asset", "a/../asset", "a//asset", "C:\\asset"):
        with pytest.raises(SchemaError):
            scene_content_hash({path: sha256("asset")})


def certified_receipt(manifest):
    receipt = make_qualification(manifest, qualification="certified",
        versions={key: sha256(key) for key in CERTIFICATION_VERSION_KEYS})
    receipt["status"] = "passed"
    for level in receipt["levels"].values():
        level.update(status="passed", evidence_refs=["native.json"])
    receipt["evidence"] = {name: sha256(name) for name in (
        "native.json", "cold.json", "attempt.json", "actions.jsonl", "observations.jsonl",
        "events.jsonl", "frame.png")}
    receipt["initial_state_digest"] = sha256("measured native state")
    receipt["cold_start"] = {"status": "passed", "comparison_tier": "T1_state_tolerance",
                             "process_mode": "independent_process", "evidence_ref": "cold.json"}
    receipt["witness"] = {"task_success": True, "native_execution": True,
                          "attempt_ref": "attempt.json", "actions_ref": "actions.jsonl",
                          "observations_ref": "observations.jsonl", "events_ref": "events.jsonl",
                          "media_refs": ["frame.png"]}
    return receipt


def test_qualification_requires_native_witness_and_cold_start(manifest):
    receipt = certified_receipt(manifest)
    validate_qualification(receipt)
    for mutate in (
        lambda q: q["levels"]["V3"].update(status="unknown"),
        lambda q: q["cold_start"].update(status="failed"),
        lambda q: q["witness"].update(task_success=False),
        lambda q: q["witness"].update(native_execution=False),
        lambda q: q["witness"].update(valid_for_metrics=True),
        lambda q: q["witness"].update(media_refs=[]),
        lambda q: q["evidence"].pop("actions.jsonl"),
        lambda q: q["versions"].pop("controller"),
    ):
        changed = copy.deepcopy(receipt)
        mutate(changed)
        with pytest.raises(SchemaError):
            validate_qualification(changed)
    cached = qualification_cache_key(manifest, receipt["versions"])
    assert cached != qualification_cache_key(manifest, {**receipt["versions"], "controller": sha256("new")})


def test_static_diagnostic_does_not_imply_complete_v1_or_certification(manifest):
    receipt = make_qualification(manifest)
    receipt["status"] = "passed"
    receipt["levels"]["V0"]["status"] = "passed"
    receipt["levels"]["V1"].update(status="unknown", reason="full loaded IK sequence not measured")
    validate_qualification(receipt)
    receipt["qualification"] = "certified"
    with pytest.raises(SchemaError, match="V0–V3"):
        validate_qualification(receipt)


def test_episode_identity_has_no_attempt_results(manifest):
    identity = {key: sha256(key) for key in (
        "task", "grader", "robot", "sensors", "controller", "physics", "observation_contract", "action_contract")}
    identity.update(scene_content_hash=manifest["scene_content_hash"],
                    initialization_spec_hash=manifest["initialization_spec_hash"])
    digest = episode_spec_hash(identity)
    assert episode_key(digest, split="test", repetition=0) != episode_key(digest, split="test", repetition=1)
    with pytest.raises(SchemaError, match="unknown"):
        episode_spec_hash({**identity, "action_digest": sha256("outcome")})


def test_generation_rejections_keep_classified_reason_and_acceptance_refs(manifest):
    attempt = make_generation_attempt("request", 1, 0)
    validate_generation_attempt(attempt)
    attempt.update(status="rejected", failure_class="feasibility_unknown", reason="IK timed out")
    validate_generation_attempt(attempt)
    attempt.update(status="accepted", failure_class=None,
                   scene_spec_hash=manifest["scene_spec_hash"], scene_content_hash=manifest["scene_content_hash"])
    with pytest.raises(SchemaError, match="references"):
        validate_generation_attempt(attempt)
    attempt["refs"] = {"scene_manifest": "scene/scene_manifest.json", "qualification": "qualification.json"}
    validate_generation_attempt(attempt)


def test_se3_and_obb_predicates_are_rigid_transform_invariant():
    parent = {"position": [7., -2., 1.], "orientation": yaw_quaternion(.8)}
    box = {"position": [1., 2., .5], "orientation": yaw_quaternion(-.3)}
    points = box_corners(box["position"], box["orientation"], [.4, .8, .2])
    assert contains_points(box["position"], box["orientation"], [.5, .9, .3], points)
    world = compose_transform(parent, box)
    moved = [transform_point(parent["position"], parent["orientation"], p) for p in points]
    assert contains_points(world["position"], world["orientation"], [.5, .9, .3], moved)
    for original, transformed in zip(points, moved):
        assert inverse_transform_point(parent["position"], parent["orientation"], transformed) == pytest.approx(original)
    assert xyzw_to_wxyz(yaw_quaternion(math.pi/3)) == pytest.approx([math.cos(math.pi/6), 0, 0, .5])
    assert wxyz_to_xyzw(xyzw_to_wxyz(box["orientation"])) == pytest.approx(box["orientation"])


def test_exit_requires_full_parcel_and_rotated_non_square_box_checks_corners():
    points = box_corners([0, .1, 0], yaw_quaternion(0), [.2, .4, .1])
    assert not entirely_beyond_plane(points, [0, 0, 0], [0, 1, 0])
    assert entirely_beyond_plane(points, [0, -.11, 0], [0, 1, 0])
    rotated = box_corners([0, 0, 0], yaw_quaternion(math.pi/4), [.8, .1, .1])
    assert not contains_points([0, 0, 0], yaw_quaternion(0), [1., .2, .2], rotated)
