"""Append-only EaL bundle recording with atomic, immutable sealing.

Each recorder writes to a sibling ``.<id>.part`` directory.  A bundle becomes
visible to readers only after its manifest and ``FINALIZED`` marker have been
fsynced and the directory has been atomically renamed.  Existing sealed
directories are never replaced or modified; interrupted ``.part`` directories
remain available for explicit resume.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .schema import (
    EALContract,
    canonical_json,
    sha256,
    validate_document,
)


class RecorderError(RuntimeError):
    pass


class ImmutableBundleError(RecorderError):
    pass


class BundleNotFinalized(RecorderError):
    pass


_RESERVED = {"file_manifest.json", "manifest.sha256", "FINALIZED", ".lock"}


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
        _fsync_dir(path.parent)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def _file_digest(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _safe_relative(path: str | os.PathLike[str]) -> Path:
    candidate = Path(path)
    text = os.fspath(path)
    # Backslashes are rejected even on POSIX so a bundle produced on Linux
    # cannot become an escaping path when consumed on Windows.
    if "\\" in text or ":" in text.split("/", 1)[0] or candidate.is_absolute() or ".." in candidate.parts:
        raise RecorderError(f"path escapes bundle: {path!s}")
    if not candidate.parts or any(part in ("", ".") for part in candidate.parts):
        raise RecorderError(f"invalid bundle path: {path!s}")
    return candidate


def _manifest_entries(bundle: Path) -> dict[str, dict[str, Any]]:
    resolved_root = bundle.resolve()
    entries: dict[str, dict[str, Any]] = {}
    for path in sorted(bundle.rglob("*")):
        if path.is_dir() and path.name.startswith(".") and path.name.endswith(".part"):
            raise RecorderError(f"cannot seal bundle with unsealed child: {path.relative_to(bundle)}")
        if not path.is_file() or path.name in _RESERVED:
            continue
        relative = path.relative_to(bundle)
        # A bundle-local symlink must resolve inside this bundle.  Symlinked
        # evidence outside the output root would make hashes non-reproducible.
        target = path.resolve()
        if not str(target).startswith(str(resolved_root) + os.sep):
            raise RecorderError(f"bundle symlink escapes output root: {relative}")
        entries[relative.as_posix()] = {
            "path": relative.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _file_digest(path),
        }
    return entries


def bundle_digest(entries: Mapping[str, Mapping[str, Any]]) -> str:
    rows = [
        {"path": key, "bytes": int(value["bytes"]), "sha256": str(value["sha256"])}
        for key, value in sorted(entries.items())
    ]
    return sha256(rows)


def read_finalized(bundle: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(bundle)
    marker = path / "FINALIZED"
    if not marker.is_file():
        raise BundleNotFinalized(str(path))
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleNotFinalized(f"invalid FINALIZED marker: {path}") from exc
    entries = _manifest_entries(path)
    digest = bundle_digest(entries)
    if data.get("manifest_sha256") != digest:
        raise RecorderError(f"manifest digest mismatch for {path}")
    digest_file = path / "manifest.sha256"
    if not digest_file.is_file() or digest_file.read_text(encoding="utf-8").strip() != digest:
        raise RecorderError(f"manifest.sha256 mismatch for {path}")
    listed = json.loads((path / "file_manifest.json").read_text(encoding="utf-8"))
    if listed.get("files") != entries or listed.get("bundle_sha256") != digest:
        raise RecorderError(f"file manifest mismatch for {path}")
    if "files" in data and data["files"] != entries:
        raise RecorderError(f"FINALIZED file receipt mismatch for {path}")
    return data


class BundleRecorder:
    """Base writer used for runs, episodes, attempts and replay evidence."""

    kind = "bundle"
    manifest_name = "manifest.json"

    def __init__(
        self,
        output_root: str | os.PathLike[str],
        object_id: str,
        *,
        manifest: Mapping[str, Any] | EALContract | None = None,
        resume: bool = False,
    ) -> None:
        self.output_root = Path(output_root)
        self.object_id = str(object_id)
        if not self.object_id or Path(self.object_id).name != self.object_id or self.object_id in (".", ".."):
            raise RecorderError(f"invalid object id: {object_id!r}")
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.final_path = self.output_root / self.object_id
        self.part_path = self.output_root / f".{self.object_id}.part"
        if self.final_path.exists():
            # A finalized bundle is immutable.  Even a non-finalized directory
            # is left untouched: callers must choose a fresh id or repair it.
            raise ImmutableBundleError(str(self.final_path))
        if self.part_path.exists() and not resume:
            # Existing partial data is valuable evidence; never delete it.
            raise RecorderError(f"partial bundle exists; pass resume=True: {self.part_path}")
        self.part_path.mkdir(parents=True, exist_ok=True)
        self._sealed = False
        if manifest is not None:
            self.write_contract(self.manifest_name, manifest)

    @property
    def path(self) -> Path:
        return self.part_path

    def _target(self, relative: str | os.PathLike[str]) -> Path:
        safe = _safe_relative(relative)
        target = self.part_path / safe
        resolved = target.parent.resolve()
        bundle_root = self.part_path.resolve()
        if resolved != bundle_root and not str(resolved).startswith(str(bundle_root) + os.sep):
            raise RecorderError(f"path escapes bundle: {relative!s}")
        if target.exists() and target.is_symlink():
            raise ImmutableBundleError(f"refusing to write through symlink: {relative!s}")
        return target

    def write_bytes(self, relative: str | os.PathLike[str], payload: bytes, *, append: bool = False) -> Path:
        if self._sealed:
            raise ImmutableBundleError(self.object_id)
        target = self._target(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if append:
            with target.open("ab") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        elif target.exists():
            # Resume is idempotent only for exactly identical bytes.
            if target.read_bytes() != payload:
                raise ImmutableBundleError(f"existing file differs: {relative!s}")
        else:
            _atomic_write(target, payload)
        return target

    def link_bytes(self, relative: str | os.PathLike[str], source: str | os.PathLike[str]) -> Path:
        """Publish an already-written payload without copying its bytes.

        The source file is hard-linked into the bundle, so a payload that was
        written once (a camera frame, for example) is stored once. The link
        is atomic so a partially linked file is never visible under its final
        reference, and an existing reference is
        accepted only when it already holds the same bytes.
        """
        if self._sealed:
            raise ImmutableBundleError(self.object_id)
        target = self._target(relative)
        origin = Path(source)
        if origin.is_symlink() or not origin.is_file():
            raise RecorderError(f"link source must be a regular file: {source!s}")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            # link(2) publishes a complete file atomically and refuses to
            # replace an existing reference, including concurrent publishers.
            os.link(origin, target)
        except FileExistsError:
            if (target.is_symlink() or not target.is_file()
                    or target.stat().st_size != origin.stat().st_size
                    or (not os.path.samefile(target, origin)
                        and _file_digest(target) != _file_digest(origin))):
                raise ImmutableBundleError(f"existing file differs: {relative!s}")
        return target

    def write_json(self, relative: str | os.PathLike[str], document: Mapping[str, Any], *, validate: bool = True) -> Path:
        value = dict(document)
        if validate and isinstance(value.get("schema"), str) and value["schema"].startswith("fede.eal."):
            value = validate_document(value)
        return self.write_bytes(relative, (canonical_json(value) + "\n").encode("utf-8"))

    def write_contract(self, relative: str | os.PathLike[str], contract: Mapping[str, Any] | EALContract) -> Path:
        value = contract.to_dict() if hasattr(contract, "to_dict") else dict(contract)
        return self.write_json(relative, value)

    def append_jsonl(self, relative: str | os.PathLike[str], row: Mapping[str, Any] | EALContract) -> Path:
        value = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        if isinstance(value.get("schema"), str) and value["schema"].startswith("fede.eal."):
            value = validate_document(value)
        # Explicitly append a real LF byte.  This guards against the literal
        # ``\\n`` bug in older worker instrumentation.
        return self.write_bytes(relative, (canonical_json(value) + "\n").encode("utf-8"), append=True)

    def append_jsonl_batch(self, relative: str | os.PathLike[str], rows: Iterable[Mapping[str, Any] | EALContract],
                           *, batch_size: int = 256) -> Path | None:
        """Validate bounded batches and durably append identical JSONL bytes.

        The existing single-row API retains its per-row durability. This opt-in
        API fsyncs each batch; sealing still fsyncs and verifies every file.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 1024:
            raise ValueError("batch_size must be an integer between 1 and 1024")
        if self._sealed:
            raise ImmutableBundleError(self.object_id)
        # Validate the path even for an empty iterable, without creating a file.
        self._target(relative)
        pending, target = [], None
        for row in rows:
            value = row.to_dict() if hasattr(row, "to_dict") else dict(row)
            if isinstance(value.get("schema"), str) and value["schema"].startswith("fede.eal."):
                value = validate_document(value)
            pending.append((canonical_json(value) + "\n").encode("utf-8"))
            if len(pending) == batch_size:
                target = self.write_bytes(relative, b"".join(pending), append=True)
                pending.clear()
        if pending:
            target = self.write_bytes(relative, b"".join(pending), append=True)
        return target

    def seal(self) -> dict[str, Any]:
        if self._sealed:
            return read_finalized(self.final_path)
        if self.final_path.exists():
            raise ImmutableBundleError(str(self.final_path))
        # Flush every regular file before calculating the digest.
        for path in self.part_path.rglob("*"):
            if path.is_file():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
        entries = _manifest_entries(self.part_path)
        digest = bundle_digest(entries)
        file_manifest = {"schema": "fede.eal.file_manifest.v1", "files": entries, "bundle_sha256": digest}
        _atomic_write(self.part_path / "file_manifest.json", (canonical_json(file_manifest) + "\n").encode())
        _atomic_write(self.part_path / "manifest.sha256", (digest + "\n").encode())
        marker = {
            "schema": "fede.eal.finalized.v1",
            "object_id": self.object_id,
            "kind": self.kind,
            "manifest_sha256": digest,
            # Keep a compact marker receipt for restart/reconcile tools; the
            # authoritative file inventory remains file_manifest.json.
            "files": entries,
        }
        _atomic_write(self.part_path / "FINALIZED", (canonical_json(marker) + "\n").encode())
        _fsync_dir(self.part_path)
        os.replace(self.part_path, self.final_path)
        _fsync_dir(self.output_root)
        self._sealed = True
        return marker

    # Compatibility spelling used by the legacy storage API.
    finalize = seal

    def verify(self) -> dict[str, Any]:
        return read_finalized(self.final_path if self.final_path.exists() else self.part_path)


class RunRecorder(BundleRecorder):
    kind = "run"
    manifest_name = "run_manifest.json"

    def episode(self, episode_id: str, *, manifest: Mapping[str, Any] | EALContract | None = None, resume: bool = False) -> EpisodeRecorder:
        return EpisodeRecorder(self.path, episode_id, manifest=manifest, resume=resume)

    record_episode = episode


class EpisodeRecorder(BundleRecorder):
    kind = "episode"
    manifest_name = "episode.json"

    def attempt(self, attempt_id: str, *, manifest: Mapping[str, Any] | EALContract | None = None, resume: bool = False) -> AttemptRecorder:
        return AttemptRecorder(self.path, attempt_id, manifest=manifest, resume=resume)

    record_attempt = attempt


class AttemptRecorder(BundleRecorder):
    kind = "attempt"
    manifest_name = "attempt.json"

    def append_action(self, action: Mapping[str, Any] | EALContract) -> Path:
        return self.append_jsonl("action_edges.jsonl", action)

    record_action = append_action

    def append_event(self, event: Mapping[str, Any] | EALContract) -> Path:
        return self.append_jsonl("events.jsonl", event)

    record_event = append_event

    def checkpoint(self, checkpoint_id: str, *, manifest: Mapping[str, Any] | EALContract | None = None, resume: bool = False) -> CheckpointRecorder:
        return CheckpointRecorder(self.path, checkpoint_id, manifest=manifest, resume=resume)


class CheckpointRecorder(BundleRecorder):
    kind = "checkpoint"
    manifest_name = "checkpoint.json"


__all__ = [
    "AttemptRecorder", "BundleNotFinalized", "BundleRecorder", "CheckpointRecorder",
    "EpisodeRecorder", "ImmutableBundleError", "RecorderError", "RunRecorder", "bundle_digest",
    "read_finalized",
]
