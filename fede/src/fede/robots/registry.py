"""Robot catalog with explicit separation of availability and qualification.

A catalog entry is not an implemented controller. USD presence is not physical
validation, and a successful articulation smoke test is not task qualification.
Callers must preserve these distinctions in benchmark manifests and scheduling.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else workspace_root()


def list_robots(root: str | Path | None = None) -> tuple[dict[str, Any], ...]:
    path = _root(root) / "configs/robots/catalog.json"
    payload = json.loads(path.read_text())
    robots = payload["robots"]
    names = [robot["id"] for robot in robots]
    if len(set(names)) != len(names):
        raise ValueError("Robot catalog contains duplicate IDs")
    return tuple(robots)


def get_robot_profile(robot_id: str, root: str | Path | None = None) -> dict[str, Any]:
    """Read a profile without triggering a download or simulator import."""
    base = _root(root)
    for entry in list_robots(base):
        if entry["id"] == robot_id or robot_id in entry.get("aliases", []):
            result = dict(entry)
            profile_path = base / entry.get("profile_path", f"assets/robots/{entry['id']}/profile.json")
            if profile_path.is_file():
                profile = json.loads(profile_path.read_text())
                if profile.get("id") != entry["id"]:
                    raise ValueError(f"Profile identity mismatch for {entry['id']}")
                result.update(profile)
            return result
    raise KeyError(f"Unknown robot {robot_id!r}")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inside(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Asset path escapes package: {relative}")
    return path


def asset_status(profile: dict[str, Any] | str, root: str | Path | None = None) -> dict[str, Any]:
    """Verify installed source hashes; never infer qualification from file presence."""
    base = _root(root)
    if isinstance(profile, str):
        profile = get_robot_profile(profile, base)
    # Existing project asset roots may be explicit symlinks to shared storage.
    # Trust the catalog's declared package root, then constrain manifest paths
    # to that resolved package (never let a manifest select an outside file).
    relative = Path(profile.get("asset_directory", f"assets/robots/{profile['id']}"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe catalog asset directory: {relative}")
    package = (base / relative).resolve()
    manifest_path = package / "source_manifest.json"
    source_exists = (base / profile.get("source_path", "__missing__")).is_file()
    source_verified, errors, revision = False, [], None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        revision = manifest.get("revision")
        files = manifest.get("files", [])
        if not files:
            errors.append("empty_source_manifest")
        declared = profile.get("source") or {}
        for field in ("repository", "revision", "license"):
            if declared.get(field) is not None and manifest.get(field) != declared[field]:
                errors.append(f"source_provenance_mismatch:{field}")
        paths = [item["path"] for item in files]
        if len(set(paths)) != len(paths):
            errors.append("duplicate_source_manifest_path")
        entrypoint = (base / profile.get("source_path", "__missing__")).resolve()
        if not entrypoint.is_relative_to(package):
            errors.append("source_entrypoint_outside_package")
        elif str(entrypoint.relative_to(package)) not in paths:
            errors.append("source_entrypoint_not_manifested")
        license_path = manifest.get("license_path")
        if not isinstance(license_path, str) or license_path not in paths:
            errors.append("source_license_not_manifested")
        for item in files:
            path = _inside(package, item["path"])
            if not path.is_file():
                errors.append(f"missing:{item['path']}")
            elif _digest(path) != item["sha256"]:
                errors.append(f"hash_mismatch:{item['path']}")
        source_verified = source_exists and bool(files) and not errors
    usd = base / profile.get("usd_path", "__missing__")
    usd_exists = usd.is_file()
    usd_verified = usd_exists and profile.get("usd_sha256") == _digest(usd)
    validation = profile.get("validation", {})
    # Validation is valid only for the exact USD digest captured in its receipt.
    receipt = base / validation.get("receipt", "__missing__")
    structural = dynamic = False
    if usd_verified and receipt.is_file():
        payload = json.loads(receipt.read_text())
        digest_matches = payload.get("usd_sha256") == profile["usd_sha256"]
        structural = digest_matches and payload.get("structural_pass") is True
        if structural and payload.get("physics_pass") is True:
            native_ref = payload.get("native_receipt")
            native = base / native_ref if isinstance(native_ref, str) else None
            if native is None or not native.is_file():
                errors.append("native_validation_receipt_missing")
            elif payload.get("native_receipt_sha256") != _digest(native):
                errors.append("native_validation_receipt_hash_mismatch")
            else:
                native_payload = json.loads(native.read_text())
                dynamic = (native_payload.get("usd_sha256") == profile["usd_sha256"]
                           and native_payload.get("physics_pass") is True)
                if not dynamic:
                    errors.append("native_validation_receipt_not_passing_for_asset")
    return {"id": profile["id"], "source_available": source_exists,
            "source_verified": source_verified, "source_revision": revision,
            "usd_available": usd_exists, "usd_verified": usd_verified,
            "structural_validation": structural, "physics_validation": dynamic,
            "task_qualified": [], "errors": errors}


def require_robot_capabilities(
    robot_id: str, required: Iterable[str], *, root: str | Path | None = None,
    require_usd: bool = True, require_physics: bool = False,
) -> dict[str, Any]:
    """Reject incompatible or missing embodiments before creating an EAL run."""
    profile = get_robot_profile(robot_id, root)
    missing = sorted(set(required) - set(profile.get("capabilities", [])))
    if missing:
        raise ValueError(f"Robot {profile['id']} lacks capabilities: {', '.join(missing)}")
    if require_usd or require_physics:
        state = asset_status(profile, root)
        if not state["source_verified"] or not state["usd_verified"] or not state["structural_validation"]:
            raise ValueError(f"Robot {profile['id']} has no verified, structurally valid USD asset")
        if require_physics and not state["physics_validation"]:
            raise ValueError(f"Robot {profile['id']} has no verified native physics validation")
    return profile
