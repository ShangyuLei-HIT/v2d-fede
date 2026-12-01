"""SQLite/index facade for canonical EaL bundles.

``EALStore`` only indexes sealed directories.  Partial directories are kept
for resume and diagnostics but never appear in the formal run index.  Index
updates are append-only with respect to an object id: a finalized row cannot
be replaced or deleted.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .recorder import (
    BundleRecorder,
    EpisodeRecorder,
    ImmutableBundleError,
    RecorderError,
    RunRecorder,
    read_finalized,
)
from .schema import RunManifest, canonical_json, validate_document


class StorageError(RuntimeError):
    pass


class EALStore:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.runs_root = self.root / "runs"
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "index.sqlite"
        self.db = sqlite3.connect(self.db_path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                path TEXT NOT NULL,
                manifest_sha256 TEXT,
                payload TEXT NOT NULL,
                finalized INTEGER NOT NULL DEFAULT 0,
                revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS bundles (
                bundle_id TEXT PRIMARY KEY,
                run_id TEXT,
                kind TEXT NOT NULL,
                path TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                payload TEXT NOT NULL,
                finalized INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(run_id) REFERENCES runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS journal (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                object_id TEXT NOT NULL,
                digest TEXT,
                payload TEXT NOT NULL
            );
            """
        )
        self.db.commit()
        self.reconcile()

    def close(self) -> None:
        self.db.close()

    def _journal(self, action: str, object_id: str, digest: str | None, payload: Mapping[str, Any]) -> None:
        self.db.execute(
            "INSERT INTO journal(action,object_id,digest,payload) VALUES(?,?,?,?)",
            (action, object_id, digest, canonical_json(payload)),
        )

    def begin_run(self, manifest: Mapping[str, Any] | RunManifest, *, resume: bool = False) -> RunRecorder:
        payload = manifest.to_dict() if hasattr(manifest, "to_dict") else dict(manifest)
        payload = validate_document(payload, schema="fede.eal.run.v1")
        run_id = str(payload["run_id"])
        row = self.db.execute("SELECT finalized,payload FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row and row["finalized"]:
            raise ImmutableBundleError(run_id)
        recorder = RunRecorder(self.runs_root, run_id, manifest=payload, resume=resume)
        if not row:
            self.db.execute(
                "INSERT INTO runs(run_id,status,path,payload,finalized) VALUES(?,?,?,?,0)",
                (run_id, payload.get("status", "running"), str(recorder.part_path), canonical_json(payload)),
            )
        self.db.commit()
        return recorder

    def finalize_run(self, recorder: RunRecorder, *, status: str | None = None) -> dict[str, Any]:
        run_id = recorder.object_id
        row = self.db.execute("SELECT finalized FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row and row["finalized"]:
            raise ImmutableBundleError(run_id)
        marker = recorder.seal()
        payload = json.loads((recorder.final_path / "run_manifest.json").read_text(encoding="utf-8"))
        existing_status = payload.get("status", "running")
        final_status = status or ("complete" if existing_status == "running" else existing_status)
        self.db.execute(
            "UPDATE runs SET status=?,path=?,manifest_sha256=?,payload=?,finalized=1,revision=revision+1 WHERE run_id=?",
            (final_status, str(recorder.final_path), marker["manifest_sha256"], canonical_json(payload), run_id),
        )
        self._journal("finalize", run_id, marker["manifest_sha256"], marker)
        self.db.commit()
        return marker

    def begin_episode(self, run: RunRecorder | str, episode_id: str, *, manifest: Mapping[str, Any] | None = None, resume: bool = False) -> EpisodeRecorder:
        recorder = run if isinstance(run, RunRecorder) else RunRecorder(self.runs_root, str(run), resume=True)
        return recorder.episode(episode_id, manifest=manifest, resume=resume)

    def register_bundle(self, *, run_id: str, recorder: BundleRecorder, marker: Mapping[str, Any]) -> None:
        if recorder.final_path.exists() is False:
            raise StorageError("only sealed bundles can be indexed")
        row = self.db.execute("SELECT finalized FROM bundles WHERE bundle_id=?", (recorder.object_id,)).fetchone()
        if row and row["finalized"]:
            existing = self.db.execute("SELECT manifest_sha256 FROM bundles WHERE bundle_id=?", (recorder.object_id,)).fetchone()
            if existing and existing["manifest_sha256"] == marker.get("manifest_sha256"):
                return
            raise ImmutableBundleError(recorder.object_id)
        payload = marker
        self.db.execute(
            "INSERT INTO bundles(bundle_id,run_id,kind,path,manifest_sha256,payload,finalized) VALUES(?,?,?,?,?,?,1)",
            (recorder.object_id, run_id, recorder.kind, str(recorder.final_path), marker["manifest_sha256"], canonical_json(payload)),
        )
        self._journal("index", recorder.object_id, marker["manifest_sha256"], payload)
        self.db.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def get_bundle(self, bundle_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM bundles WHERE bundle_id=?", (bundle_id,)).fetchone()
        return dict(row) if row else None

    def reconcile(self) -> dict[str, int]:
        """Rebuild missing finalized index rows without mutating bundles."""

        found = 0
        skipped = 0
        for path in sorted(self.runs_root.iterdir() if self.runs_root.exists() else ()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            marker_path = path / "FINALIZED"
            if not marker_path.exists():
                skipped += 1
                continue
            try:
                marker = read_finalized(path)
                manifest_path = path / "run_manifest.json"
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                validate_document(payload, schema="fede.eal.run.v1")
            except (OSError, ValueError, json.JSONDecodeError, RecorderError):
                skipped += 1
                continue
            row = self.db.execute("SELECT finalized FROM runs WHERE run_id=?", (path.name,)).fetchone()
            if row and row["finalized"]:
                continue
            self.db.execute(
                "INSERT INTO runs(run_id,status,path,manifest_sha256,payload,finalized) VALUES(?,?,?,?,?,1) "
                "ON CONFLICT(run_id) DO UPDATE SET status=excluded.status,path=excluded.path,manifest_sha256=excluded.manifest_sha256,payload=excluded.payload,finalized=1",
                (path.name, payload.get("status", "complete"), str(path), marker["manifest_sha256"], canonical_json(payload)),
            )
            found += 1
        self.db.commit()
        return {"indexed": found, "skipped": skipped}


Store = EALStore

__all__ = ["EALStore", "StorageError", "Store"]
