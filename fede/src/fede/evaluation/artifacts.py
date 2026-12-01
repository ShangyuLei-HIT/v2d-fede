"""CAS references and finalization for the native campaign's existing files.

Large streams are hard-linked, never read into RAM or copied into a second
attempt tree. Hash names do not look like attempt.json to dataset collectors.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fede_runtime.ids import canonical_bytes, file_sha256

POLICY = "hardlink-cas-finalized-v1"


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, value):
    temporary = path.with_name("." + path.name + ".part")
    with temporary.open("xb") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _sync_dir(path.parent)


def _blob_name(digest):
    algorithm, value = digest.split(":", 1)
    if algorithm != "sha256" or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid CAS digest")
    return f"blobs/sha256/{value[:2]}/{value[2:]}"


def _file(root, name):
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError(f"missing or unsafe CAS artifact: {name}")
    return path


def _link(root, path, digest):
    target = root / _blob_name(digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.parent.resolve().is_relative_to(root) or target.is_symlink():
        raise ValueError("unsafe CAS blob path")
    try:
        os.link(path, target)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
        _sync_dir(target.parent)
    except FileExistsError:
        if not target.is_file() or file_sha256(target) != digest:
            raise ValueError("existing CAS blob changed") from None
    return str(target.relative_to(root))


def finalize_cell(root, directory, *, cell_id, attempt, plan_sha256, artifacts):
    """Seal callback artifacts before publishing the receipt in SQLite."""
    root, directory = Path(root).resolve(), Path(directory).resolve()
    manifest_path, marker_path = directory / "cas_manifest.json", directory / "FINALIZED"
    if manifest_path.exists() or marker_path.exists():
        raise ValueError("cell already finalized or uses reserved finalization filenames")
    files = {}
    for name, digest in sorted(artifacts.items()):
        source = _file(root, name)
        if not source.is_relative_to(directory):
            raise ValueError("cell artifact escapes execution directory")
        files[name] = {"sha256": digest, "bytes": source.stat().st_size,
                       "blob": _link(root, source, digest)}
    manifest = {"schema": "fede.matrix.cas_manifest.v1", "cell_id": cell_id,
                "execution_attempt": attempt, "plan_sha256": plan_sha256, "files": files}
    _write(manifest_path, manifest)
    digest = file_sha256(manifest_path)
    manifest_blob = _link(root, manifest_path, digest)
    marker = {"schema": "fede.matrix.finalized.v1", "cell_id": cell_id,
              "execution_attempt": attempt, "plan_sha256": plan_sha256,
              "manifest_sha256": digest, "manifest_blob": manifest_blob}
    _write(marker_path, marker)
    finalization = {"marker": str(marker_path.relative_to(root)), "sha256": file_sha256(marker_path),
                    "manifest": str(manifest_path.relative_to(root)), "manifest_sha256": digest}
    additional = {finalization["marker"]: finalization["sha256"],
                  finalization["manifest"]: finalization["manifest_sha256"]}
    return finalization, additional


def verify_finalization(root, receipt, *, required=False):
    """Check both raw-file receipts and their deduplicated CAS bindings."""
    root = Path(root).resolve()
    finalization = receipt.get("finalization")
    if not finalization:
        if required:
            raise ValueError("campaign receipt is missing required FINALIZED evidence")
        return False
    marker_path = _file(root, finalization["marker"])
    manifest_path = _file(root, finalization["manifest"])
    if (file_sha256(marker_path) != finalization["sha256"]
            or file_sha256(manifest_path) != finalization["manifest_sha256"]):
        raise ValueError("cell finalization changed")
    marker = json.loads(marker_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if (marker.get("schema") != "fede.matrix.finalized.v1"
            or manifest.get("schema") != "fede.matrix.cas_manifest.v1"
            or marker.get("manifest_sha256") != finalization["manifest_sha256"]):
        raise ValueError("invalid cell finalization manifest")
    for value in (manifest, marker):
        if (value.get("cell_id") != receipt["row"]["cell_id"]
                or value.get("plan_sha256") != receipt["plan_sha256"]):
            raise ValueError("CAS manifest is not bound to this campaign cell")
    if marker.get("execution_attempt") != manifest.get("execution_attempt"):
        raise ValueError("CAS execution attempt mismatch")
    expected = {k: v for k, v in receipt["artifacts"].items()
                if k not in (finalization["manifest"], finalization["marker"])}
    if {k: v["sha256"] for k, v in manifest["files"].items()} != expected:
        raise ValueError("CAS manifest does not match the receipt artifacts")
    checks = [*manifest["files"].values(),
              {"blob": marker["manifest_blob"], "sha256": finalization["manifest_sha256"],
               "bytes": manifest_path.stat().st_size}]
    for value in checks:
        if value["blob"] != _blob_name(value["sha256"]):
            raise ValueError("CAS blob path does not match its digest")
        blob = _file(root, value["blob"])
        if blob.stat().st_size != value["bytes"] or file_sha256(blob) != value["sha256"]:
            raise ValueError("CAS artifact changed")
    return True
