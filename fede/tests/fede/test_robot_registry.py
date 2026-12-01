"""Prevent uninstalled/tampered robot catalog entries becoming runnable claims."""

import hashlib
import json

import pytest

from fede.robots.registry import asset_status, get_robot_profile, require_robot_capabilities


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def robot_workspace(tmp_path):
    package = tmp_path / "assets/robots/demo"
    package.mkdir(parents=True)
    source = package / "source.xml"
    source.write_text("<robot/>")
    license_file = package / "LICENSE"
    license_file.write_text("MIT test fixture")
    usd = package / "robot.usd"
    usd.write_text("#usda 1.0")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    entry = {"id": "demo", "aliases": ["alias"], "asset_directory": "assets/robots/demo",
             "source_path": "assets/robots/demo/source.xml",
             "capabilities": ["mobile_base", "dual_arm", "bimanual_grasp"]}
    _write(tmp_path / "configs/robots/catalog.json", {"robots": [entry]})
    _write(package / "source_manifest.json", {"revision": "a" * 40,
           "license": "MIT", "license_path": "LICENSE",
           "files": [{"path": "source.xml", "sha256": sha(source)},
                     {"path": "LICENSE", "sha256": sha(license_file)}]})
    _write(package / "profile.json", {"id": "demo", "usd_path": "assets/robots/demo/robot.usd",
           "usd_sha256": sha(usd), "validation": {"receipt": "validation.json"}})
    _write(tmp_path / "native.json", {"usd_sha256": sha(usd), "physics_pass": True})
    _write(tmp_path / "validation.json", {"usd_sha256": sha(usd), "structural_pass": True,
           "physics_pass": True, "native_receipt": "native.json",
           "native_receipt_sha256": sha(tmp_path / "native.json")})
    return tmp_path


def test_alias_resolves_profile_without_equating_catalog_with_runtime(robot_workspace):
    profile = get_robot_profile("alias", robot_workspace)
    result = asset_status(profile, robot_workspace)
    assert profile["id"] == "demo"
    assert result["source_verified"] and result["physics_validation"]
    assert result["task_qualified"] == []


def test_modified_usd_invalidates_both_structural_and_physics_receipt(robot_workspace):
    (robot_workspace / "assets/robots/demo/robot.usd").write_text("changed")
    state = asset_status("demo", robot_workspace)
    assert state["usd_available"]
    assert not state["usd_verified"]
    assert not state["structural_validation"]
    assert not state["physics_validation"]
    with pytest.raises(ValueError, match="verified"):
        require_robot_capabilities("demo", ["mobile_base"], root=robot_workspace)


def test_source_integrity_and_incompatible_robot_rejected(robot_workspace):
    (robot_workspace / "assets/robots/demo/source.xml").write_text("modified")
    state = asset_status("demo", robot_workspace)
    assert not state["source_verified"]
    assert state["errors"] == ["hash_mismatch:source.xml"]
    with pytest.raises(ValueError, match="verified"):
        require_robot_capabilities("demo", ["mobile_base"], root=robot_workspace)
    with pytest.raises(ValueError, match="lacks capabilities"):
        require_robot_capabilities("demo", ["dexterous_hands"], root=robot_workspace)


def test_missing_asset_is_catalog_only(robot_workspace):
    (robot_workspace / "assets/robots/demo/robot.usd").unlink()
    state = asset_status("demo", robot_workspace)
    assert not state["usd_available"]
    assert state["task_qualified"] == []


def test_source_manifest_cannot_escape_package(robot_workspace):
    _write(robot_workspace / "assets/robots/demo/source_manifest.json",
           {"files": [{"path": "../../../../outside", "sha256": "bad"}]})
    with pytest.raises(ValueError, match="escapes"):
        asset_status("demo", robot_workspace)


def test_real_catalog_distinguishes_aloha_fixed_base_from_mobile_tiago():
    assert "wheeled_base" in get_robot_profile("pal_tiago_dual")["capabilities"]
    assert "mobile_base" not in get_robot_profile("aloha")["capabilities"]
    with pytest.raises(ValueError, match="lacks capabilities"):
        require_robot_capabilities("aloha", ["mobile_base"], require_usd=False)


def test_model_capabilities_do_not_inherit_absent_hardware():
    # The upstream FR3 arm asset does not include its optional gripper; the
    # Google robot asset does not include wheels even though the product did.
    assert "parallel_grippers" not in get_robot_profile("franka_fr3")["capabilities"]
    assert "mobile_base" not in get_robot_profile("google_robot")["capabilities"]


def test_declared_package_symlink_supports_shared_asset_storage(robot_workspace, tmp_path):
    package = robot_workspace / "assets/robots/demo"
    shared = tmp_path / "shared_assets"
    package.rename(shared)
    package.symlink_to(shared, target_is_directory=True)
    assert asset_status("demo", robot_workspace)["source_verified"]


@pytest.mark.parametrize("omitted", ["source.xml", "LICENSE"])
def test_source_manifest_cannot_omit_entrypoint_or_license(robot_workspace, omitted):
    path = robot_workspace / "assets/robots/demo/source_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"] = [entry for entry in manifest["files"] if entry["path"] != omitted]
    _write(path, manifest)
    assert not asset_status("demo", robot_workspace)["source_verified"]
    with pytest.raises(ValueError, match="verified"):
        require_robot_capabilities("demo", [], root=robot_workspace)


def test_source_revision_must_match_catalog_pin(robot_workspace):
    path = robot_workspace / "configs/robots/catalog.json"
    catalog = json.loads(path.read_text())
    catalog["robots"][0]["source"] = {"revision": "b" * 40, "license": "MIT"}
    _write(path, catalog)
    status = asset_status("demo", robot_workspace)
    assert not status["source_verified"]
    assert "source_provenance_mismatch:revision" in status["errors"]


def test_tampered_native_receipt_blocks_physics_dispatch(robot_workspace):
    # Summary still says pass, but native evidence changed after its digest was sealed.
    _write(robot_workspace / "native.json", {"physics_pass": False})
    status = asset_status("demo", robot_workspace)
    assert status["structural_validation"]
    assert not status["physics_validation"]
    assert "native_validation_receipt_hash_mismatch" in status["errors"]
    with pytest.raises(ValueError, match="native physics"):
        require_robot_capabilities("demo", [], root=robot_workspace, require_physics=True)


def test_physics_dispatch_requires_native_receipt_file(robot_workspace):
    (robot_workspace / "native.json").unlink()
    assert not asset_status("demo", robot_workspace)["physics_validation"]
    with pytest.raises(ValueError, match="native physics"):
        require_robot_capabilities("demo", [], root=robot_workspace, require_physics=True)
