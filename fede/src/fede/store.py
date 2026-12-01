"""Immutable FEDE attempt bundles, CAS blobs, SQLite index and append-only journal."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fede_runtime.ids import canonical_bytes, canonical_json, file_sha256, sha256_bytes


class StoreError(RuntimeError):
    pass


class ImmutableBundleError(StoreError):
    pass


class LeaseLostError(StoreError):
    """An expired or replaced worker cannot commit an authoritative result."""


class CampaignStore:
    def __init__(self, root: str | os.PathLike[str], campaign_id: str):
        self.root = Path(root) / campaign_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.blobs = self.root / "blobs" / "sha256"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.journal = self.root / "journal" / "events.jsonl"
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "index.sqlite"
        self.db = sqlite3.connect(self.db_path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self._schema()

    def _schema(self):
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS episodes (episode_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS candidates (candidate_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS attempts (attempt_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, payload TEXT NOT NULL, finalized INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS checkpoints (checkpoint_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS attempt_outcomes (attempt_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, outcome TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events_index (event_id TEXT PRIMARY KEY, attempt_id TEXT, episode_id TEXT, type TEXT, stage TEXT, tick INTEGER, payload TEXT);
        CREATE TABLE IF NOT EXISTS jobs (job_key TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL, lease_until REAL);
        CREATE TABLE IF NOT EXISTS provider_cache (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS job_leases (job_key TEXT NOT NULL, lease_generation INTEGER NOT NULL,
            owner TEXT NOT NULL, claimed_at REAL NOT NULL, lease_until REAL NOT NULL,
            status TEXT NOT NULL, ended_at REAL, PRIMARY KEY(job_key, lease_generation));
        """)
        # Additive migration keeps old campaigns and their queued work readable.
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(jobs)")}
        for name, definition in {
            "lease_owner": "TEXT", "lease_generation": "INTEGER NOT NULL DEFAULT 0",
            "attempts": "INTEGER NOT NULL DEFAULT 0", "result": "TEXT", "error": "TEXT",
            "lease_heartbeat": "REAL", "process_identity": "TEXT",
        }.items():
            if name not in columns:
                self.db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
        self.db.commit()
        self._reconcile_attempts()

    def close(self):
        self.db.close()

    def blob(self, data: bytes | str | Mapping[str, Any]) -> str:
        if isinstance(data, Mapping):
            data = canonical_bytes(data)
        elif isinstance(data, str):
            data = data.encode()
        ref = sha256_bytes(data)
        digest = ref.split(":", 1)[1]
        target = self.blobs / digest[:2] / digest[2:]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".blob-")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, target)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        return f"blobs/sha256/{digest[:2]}/{digest[2:]}"

    def append_event(self, event: Mapping[str, Any]):
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(dict(event)) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def put_contract(self, contract: Any):
        data = contract.to_dict()
        schema = data.get("schema", "")
        kind = schema.split(".")[-2] if "." in schema else ""
        table = {
            "episode": "episodes",
            "candidate": "candidates",
            "attempt": "attempts",
            "checkpoint": "checkpoints",
        }.get(kind)
        if table is None:
            raise StoreError(f"unsupported contract schema: {schema}")
        key_field = {
            "episodes": "episode_id",
            "candidates": "candidate_id",
            "attempts": "attempt_id",
            "checkpoints": "checkpoint_id",
        }[table]
        key = data[key_field]
        if table == "attempts":
            row = self.db.execute("SELECT finalized,payload FROM attempts WHERE attempt_id=?", (key,)).fetchone()
            if row and row["finalized"]:
                if canonical_json(json.loads(row["payload"])) != canonical_json(data):
                    raise ImmutableBundleError(key)
                return key
        if table == "episodes":
            query = "INSERT OR REPLACE INTO episodes (episode_id, payload) VALUES (?, ?)"
            params = (key, canonical_json(data))
        elif table == "attempts":
            query = "INSERT INTO attempts (attempt_id, episode_id, payload, finalized) VALUES (?, ?, ?, 0) ON CONFLICT(attempt_id) DO UPDATE SET episode_id=excluded.episode_id,payload=excluded.payload WHERE attempts.finalized=0"
            params = (key, data.get("episode_id"), canonical_json(data))
        else:
            query = f"INSERT OR REPLACE INTO {table} ({key_field}, episode_id, payload) VALUES (?, ?, ?)"
            params = (key, data.get("episode_id"), canonical_json(data))
        self.db.execute(query, params)
        self.db.commit()
        return key

    def begin_attempt(
        self, attempt: Any, *, files: Mapping[str, bytes | str | Mapping[str, Any]] | None = None
    ):
        data = attempt.to_dict() if hasattr(attempt, "to_dict") else dict(attempt)
        aid = data["attempt_id"]
        eid = data["episode_id"]
        bundle = self.root / "episodes" / eid / "attempts" / aid
        part = bundle.parent / f".{aid}.part"
        if (bundle / "FINALIZED").exists() or bundle.is_dir() and (bundle / "file_manifest.json").exists():
            raise ImmutableBundleError(aid)
        if bundle.exists() and not part.exists():
            # Preserve a pre-existing unfinalized legacy directory.  It is
            # never overwritten; callers can only resume identical files.
            part = bundle
        part.mkdir(parents=True, exist_ok=True)
        attempt_path = part / "attempt.json"
        serialized = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if attempt_path.exists():
            try:
                existing = json.loads(attempt_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise StoreError("incomplete attempt.json is unreadable") from exc
            if canonical_json(existing) != canonical_json(data):
                raise ImmutableBundleError(aid)
        else:
            attempt_path.write_text(serialized, encoding="utf-8")
        # Register the attempt as soon as its immutable identity is known so
        # an interrupted orchestrator can discover and resume the bundle.
        payload = canonical_json(data)
        self.db.execute(
            "INSERT INTO attempts (attempt_id, episode_id, payload, finalized) VALUES (?, ?, ?, 0) "
            "ON CONFLICT(attempt_id) DO UPDATE SET episode_id=excluded.episode_id, payload=excluded.payload "
            "WHERE attempts.finalized=0",
            (aid, eid, payload),
        )
        self.db.commit()
        for name, value in (files or {}).items():
            target = part / name
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise StoreError(f"attempt file escapes bundle: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(value, Mapping):
                content = (canonical_json(value) + "\n").encode()
            elif isinstance(value, bytes):
                content = value
            else:
                content = str(value).encode()
            if target.exists():
                if target.read_bytes() != content:
                    raise ImmutableBundleError(f"attempt file already exists: {name}")
            else:
                target.write_bytes(content)
        self.db.execute(
            "INSERT INTO attempts (attempt_id, episode_id, payload, finalized) VALUES (?, ?, ?, 0) "
            "ON CONFLICT(attempt_id) DO UPDATE SET episode_id=excluded.episode_id,payload=excluded.payload WHERE attempts.finalized=0",
            (aid, eid, canonical_json(data)),
        )
        self.db.commit()
        return part

    def finalize_attempt(self, attempt_id: str, episode_id: str):
        bundle = self.root / "episodes" / episode_id / "attempts" / attempt_id
        part = bundle.parent / f".{attempt_id}.part"
        if (bundle / "FINALIZED").exists():
            marker = json.loads((bundle / "FINALIZED").read_text(encoding="utf-8"))
            return marker.get("manifest_sha256", "")
        if part.exists():
            bundle_for_hash = part
        elif bundle.exists():
            bundle_for_hash = bundle
        else:
            raise StoreError("attempt.json missing")
        if not (bundle_for_hash / "attempt.json").exists():
            raise StoreError("attempt.json missing")
        manifest = {
            str(path.relative_to(bundle_for_hash)): {"sha256": file_sha256(path), "bytes": path.stat().st_size}
            for path in sorted(bundle_for_hash.rglob("*"))
            if path.is_file() and path.name not in {"FINALIZED", "file_manifest.json", "manifest.sha256"}
        }
        digest = sha256_bytes(canonical_bytes(manifest))
        (bundle_for_hash / "file_manifest.json").write_text(
            canonical_json({"schema": "fede.eal.file_manifest.v1", "files": manifest, "bundle_sha256": digest}) + "\n",
            encoding="utf-8",
        )
        (bundle_for_hash / "manifest.sha256").write_text(digest + "\n", encoding="utf-8")
        (bundle_for_hash / "FINALIZED").write_text(
            canonical_json(
                {"attempt_id": attempt_id, "manifest_sha256": digest, "files": manifest}
            )
            + "\n",
            encoding="utf-8",
        )
        if part.exists() and bundle.exists():
            raise ImmutableBundleError(f"destination exists: {bundle}")
        if part.exists():
            os.replace(part, bundle)
        self.db.execute("UPDATE attempts SET finalized=1 WHERE attempt_id=?", (attempt_id,))
        self.db.commit()
        return digest

    def _reconcile_attempts(self):
        """Index finalized bundles left by a prior process before restart."""

        base = self.root / "episodes"
        if not base.exists():
            return
        for marker_path in base.glob("*/attempts/*/FINALIZED"):
            attempt_dir = marker_path.parent
            try:
                payload = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            aid, eid = payload.get("attempt_id"), payload.get("episode_id")
            if not aid or not eid:
                continue
            self.db.execute(
                "INSERT INTO attempts(attempt_id,episode_id,payload,finalized) VALUES(?,?,?,1) ON CONFLICT(attempt_id) DO UPDATE SET finalized=1 WHERE attempts.finalized=0",
                (aid, eid, canonical_json(payload)),
            )
        self.db.commit()

    def get_attempt(self, attempt_id):
        row = self.db.execute(
            "SELECT payload FROM attempts WHERE attempt_id=?", (attempt_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def enqueue(self, job_key, kind, payload):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT kind,payload FROM jobs WHERE job_key=?", (job_key,)).fetchone()
            if row and (row["kind"] != kind or row["payload"] != canonical_json(payload)):
                raise StoreError("job key already binds a different case/release/protocol: " + job_key)
            self.db.execute(
                "INSERT OR IGNORE INTO jobs (job_key,kind,payload,status,lease_until) VALUES (?,?,?,?,?)",
                (job_key, kind, canonical_json(payload), "queued", None),
            )
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    enqueue_job = enqueue

    @staticmethod
    def _lease_duration(lease_s):
        if isinstance(lease_s, bool) or not math.isfinite(lease_s) or lease_s <= 0:
            raise ValueError("lease duration must be positive and finite")
        return float(lease_s)

    @staticmethod
    def _registered_process_alive(encoded):
        """A local PID alone is insufficient: compare its boot and start tick."""
        if not encoded:
            return False
        from .eal.native_certification import process_identity
        identity = json.loads(encoded)
        try:
            return process_identity(identity["pid"]) == identity
        except (FileNotFoundError, ProcessLookupError):
            return False

    def lease_job(self, owner, *, lease_s=600, now=None):
        if not isinstance(owner, str) or not owner:
            raise ValueError("lease owner is required")
        lease_s = self._lease_duration(lease_s)
        now = time.time() if now is None else float(now)
        # BEGIN IMMEDIATE serializes selection and update across connections.
        self.db.execute("BEGIN IMMEDIATE")
        try:
            rows = self.db.execute(
                "SELECT * FROM jobs WHERE status='queued' OR "
                "(status='leased' AND lease_until<=?) ORDER BY rowid", (now,),
            ).fetchall()
            row = next((r for r in rows if not self._registered_process_alive(r["process_identity"])), None)
            if row is None:
                self.db.commit()
                return None
            key, generation = row["job_key"], row["lease_generation"] + 1
            if row["status"] == "leased":
                self.db.execute("UPDATE job_leases SET status='expired',ended_at=? "
                                "WHERE job_key=? AND lease_generation=?", (now, key, generation - 1))
            self.db.execute(
                "UPDATE jobs SET status='leased',lease_owner=?,lease_generation=?,lease_until=?,"
                "lease_heartbeat=?,attempts=attempts+1,process_identity=NULL WHERE job_key=?",
                (owner, generation, now + lease_s, now, key),
            )
            self.db.execute("INSERT INTO job_leases VALUES (?,?,?,?,?,'leased',NULL)",
                            (key, generation, owner, now, now + lease_s))
            claimed = dict(self.db.execute("SELECT * FROM jobs WHERE job_key=?", (key,)).fetchone())
            self.db.commit()
            return claimed
        except BaseException:
            self.db.rollback()
            raise

    def claim_job(self, *, lease_s=600, owner="legacy"):
        return self.lease_job(owner, lease_s=lease_s)

    def renew_job(self, key, owner, lease_generation, *, lease_s=600, now=None):
        lease_s = self._lease_duration(lease_s)
        now = time.time() if now is None else float(now)
        cursor = self.db.execute(
            "UPDATE jobs SET lease_until=?,lease_heartbeat=? WHERE job_key=? AND status='leased' "
            "AND lease_owner=? AND lease_generation=? AND lease_until>?",
            (now + lease_s, now, key, owner, lease_generation, now),
        )
        if cursor.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(key)
        self.db.execute("UPDATE job_leases SET lease_until=? WHERE job_key=? AND lease_generation=?",
                        (now + lease_s, key, lease_generation))
        self.db.commit()
        return now + lease_s

    def bind_job_process(self, key, owner, lease_generation, identity, *, now=None):
        now = time.time() if now is None else float(now)
        # process_identity() validates the owned process identity, not an arbitrary PID.
        if not self._registered_process_alive(canonical_json(identity)):
            raise StoreError("job process is no longer alive with the registered identity")
        cursor = self.db.execute(
            "UPDATE jobs SET process_identity=? WHERE job_key=? AND status='leased' AND "
            "lease_owner=? AND lease_generation=? AND lease_until>?",
            (canonical_json(identity), key, owner, lease_generation, now),
        )
        self.db.commit()
        if cursor.rowcount != 1:
            raise LeaseLostError(key)

    def finish_job(self, key, owner, *, lease_generation, result=None, error=None, now=None):
        now = time.time() if now is None else float(now)
        status = "failed" if error is not None else "done"
        encoded = canonical_json(dict(result)) if result is not None else None
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT * FROM jobs WHERE job_key=?", (key,)).fetchone()
            if row and row["status"] == status and row["lease_owner"] == owner and row["lease_generation"] == lease_generation:
                if row["result"] == encoded and row["error"] == error:
                    self.db.commit()
                    return False  # Identical completion is idempotent, never counted again.
                raise StoreError("completion already committed with different result: " + key)
            cursor = self.db.execute(
                "UPDATE jobs SET status=?,result=?,error=?,lease_until=NULL WHERE job_key=? "
                "AND status='leased' AND lease_owner=? AND lease_generation=? AND lease_until>?",
                (status, encoded, error, key, owner, lease_generation, now),
            )
            if cursor.rowcount != 1:
                raise LeaseLostError(key)
            self.db.execute("UPDATE job_leases SET status=?,ended_at=? WHERE job_key=? AND lease_generation=?",
                            (status, now, key, lease_generation))
            self.db.commit()
            return True
        except BaseException:
            self.db.rollback()
            raise

    def complete_job(self, key, status="done", *, owner=None, lease_generation=None):
        if owner is None or lease_generation is None:
            raise LeaseLostError("completion requires owner and fencing token: " + key)
        return self.finish_job(key, owner, lease_generation=lease_generation,
                               error="legacy failure" if status == "failed" else None)

    def recover_expired_jobs(self, *, now=None):
        now = time.time() if now is None else float(now)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            rows = self.db.execute("SELECT * FROM jobs WHERE status='leased' AND lease_until<=?", (now,)).fetchall()
            recovered = 0
            for row in rows:
                if self._registered_process_alive(row["process_identity"]):
                    continue  # Supervisor must stop or reconcile live physical work first.
                self.db.execute("UPDATE jobs SET status='queued',lease_owner=NULL,lease_until=NULL,process_identity=NULL WHERE job_key=?",
                                (row["job_key"],))
                self.db.execute("UPDATE job_leases SET status='expired',ended_at=? WHERE job_key=? AND lease_generation=?",
                                (now, row["job_key"], row["lease_generation"]))
                recovered += 1
            self.db.commit()
            return recovered
        except BaseException:
            self.db.rollback()
            raise
