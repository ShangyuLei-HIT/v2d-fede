"""Small durable campaign ledger used by CAP M4 smoke tests.

This module is intentionally simulator agnostic.  Jobs are leased in SQLite,
and attempt bundles are written through a ``.part`` directory followed by an
atomic rename and an immutable ``FINALIZED`` marker.  A process interruption
therefore leaves a discoverable partial bundle while completed attempts can
never be overwritten by a resume.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .ids import canonical_bytes, canonical_json, file_sha256, sha256_bytes


class CampaignLedger:
    """SQLite leases and immutable attempt bundles for one campaign."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "jobs.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_key TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                owner TEXT,
                lease_until REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                result TEXT
            );
            """
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def enqueue(self, key: str, payload: Mapping[str, Any]) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO jobs(job_key,payload,status) VALUES(?,?, 'queued')",
            (str(key), canonical_json(dict(payload))),
        )
        self.db.commit()

    def claim(self, owner: str, *, lease_s: float = 60.0) -> dict[str, Any] | None:
        now = time.time()
        self.db.execute("BEGIN IMMEDIATE")
        row = self.db.execute(
            "SELECT * FROM jobs WHERE status='queued' OR (status='leased' AND lease_until < ?) "
            "ORDER BY job_key LIMIT 1",
            (now,),
        ).fetchone()
        if row is None:
            self.db.commit()
            return None
        self.db.execute(
            "UPDATE jobs SET status='leased', owner=?, lease_until=?, attempts=attempts+1 WHERE job_key=?",
            (str(owner), now + float(lease_s), row["job_key"]),
        )
        self.db.commit()
        return {
            "job_key": row["job_key"],
            "payload": json.loads(row["payload"]),
            "attempts": int(row["attempts"]) + 1,
            "owner": str(owner),
        }

    def complete(self, key: str, owner: str, result: Mapping[str, Any]) -> None:
        cursor = self.db.execute(
            "UPDATE jobs SET status='done', owner=NULL, lease_until=NULL, result=? "
            "WHERE job_key=? AND status='leased' AND owner=?",
            (canonical_json(dict(result)), str(key), str(owner)),
        )
        self.db.commit()
        if cursor.rowcount != 1:
            raise RuntimeError(f"job is not leased by {owner}: {key}")

    def recover_expired(self, *, now: float | None = None) -> int:
        cursor = self.db.execute(
            "UPDATE jobs SET status='queued', owner=NULL, lease_until=NULL "
            "WHERE status='leased' AND lease_until < ?",
            (time.time() if now is None else float(now),),
        )
        self.db.commit()
        return int(cursor.rowcount)

    def rows(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.db.execute("SELECT * FROM jobs ORDER BY job_key")]

    def write_bundle(
        self, attempt_id: str, payload: Mapping[str, Any], *, simulate_interrupt: bool = False
    ) -> Path | None:
        """Write one immutable bundle, optionally stopping before finalize."""

        episode_id = str(payload.get("episode_id", "episode"))
        parent = self.root / "episodes" / episode_id / "attempts"
        parent.mkdir(parents=True, exist_ok=True)
        final = parent / str(attempt_id)
        part = parent / f".{attempt_id}.part"
        if (final / "FINALIZED").exists():
            existing = json.loads((final / "attempt.json").read_text(encoding="utf-8"))
            if canonical_json(existing) != canonical_json(dict(payload)):
                raise RuntimeError(f"immutable bundle mutation: {attempt_id}")
            return final
        part.mkdir(parents=True, exist_ok=True)
        attempt_file = part / "attempt.json"
        serialized = canonical_json(dict(payload)) + "\n"
        if attempt_file.exists() and attempt_file.read_text(encoding="utf-8") != serialized:
            raise RuntimeError(f"partial bundle mutation: {attempt_id}")
        attempt_file.write_text(serialized, encoding="utf-8")
        if simulate_interrupt:
            return None
        files = {
            str(path.relative_to(part)): {
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(part.rglob("*"))
            if path.is_file()
        }
        manifest = sha256_bytes(canonical_bytes(files))
        (part / "file_manifest.json").write_text(
            canonical_json({"files": files, "bundle_sha256": manifest}) + "\n",
            encoding="utf-8",
        )
        (part / "FINALIZED").write_text(
            canonical_json({"attempt_id": str(attempt_id), "manifest_sha256": manifest}) + "\n",
            encoding="utf-8",
        )
        if final.exists():
            raise RuntimeError(f"destination exists: {final}")
        os.replace(part, final)
        return final

    def finalized_attempt_ids(self) -> list[str]:
        return sorted(
            path.parent.name
            for path in (self.root / "episodes").glob("*/attempts/*/FINALIZED")
        )


__all__ = ["CampaignLedger"]
