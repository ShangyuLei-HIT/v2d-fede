"""SQLite-backed leases for FEDE jobs."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .store import CampaignStore, LeaseLostError


@dataclass(frozen=True)
class Job:
    key: str
    kind: str
    payload: dict[str, Any]
    status: str = "queued"
    owner: str | None = None
    lease_until: float | None = None
    attempts: int = 0
    result: dict[str, Any] | None = None
    lease_generation: int = 0

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Job:
        import json

        payload = row.get("payload", {})
        if isinstance(payload, str):
            payload = json.loads(payload)
        result = row.get("result")
        if isinstance(result, str):
            result = json.loads(result) if result else None
        return cls(
            str(row.get("job_key", row.get("key", ""))),
            str(row.get("kind", "")),
            dict(payload),
            str(row.get("status", "queued")),
            row.get("lease_owner", row.get("owner")),
            row.get("lease_until"),
            int(row.get("attempts", 0)),
            result,
            int(row.get("lease_generation", 0)),
        )


class Scheduler:
    """Thin orchestration layer around :class:`CampaignStore` jobs."""

    def __init__(
        self, store: CampaignStore, *, owner: str = "scheduler", lease_s: float = 600.0
    ) -> None:
        self.store = store
        self.owner = owner
        self.lease_s = float(lease_s)
        self.store._lease_duration(self.lease_s)
        self._claimed: dict[str, Job] = {}

    def enqueue(
        self, kind: str, payload: Mapping[str, Any] | None = None, *, key: str | None = None
    ) -> str:
        job_key = key or f"{kind}:{time.time_ns()}"
        if hasattr(self.store, "enqueue_job"):
            self.store.enqueue_job(job_key, kind, payload)
        else:
            self.store.enqueue(job_key, kind, payload or {})
        return job_key

    def claim(self) -> Job | None:
        if hasattr(self.store, "lease_job"):
            row = self.store.lease_job(self.owner, lease_s=self.lease_s)
        else:
            row = self.store.claim_job(lease_s=self.lease_s)
            if row is not None:
                row["lease_owner"] = self.owner
                row["status"] = "leased"
        job = Job.from_row(row) if row else None
        if job is not None:
            self._claimed[job.key] = job
        return job

    def _owned(self, job: Job | str) -> Job:
        owned = job if isinstance(job, Job) else self._claimed.get(str(job))
        if owned is None or owned.owner != self.owner or not owned.lease_generation:
            raise LeaseLostError("job completion requires the claimed owner and fencing token")
        return owned

    def renew(self, job: Job | str) -> float:
        owned = self._owned(job)
        return self.store.renew_job(owned.key, self.owner, owned.lease_generation,
                                    lease_s=self.lease_s)

    def complete(self, job: Job | str, result: Mapping[str, Any] | None = None) -> None:
        owned = self._owned(job)
        self.store.finish_job(owned.key, self.owner, lease_generation=owned.lease_generation,
                              result=result)

    def fail(self, job: Job | str, error: str) -> None:
        owned = self._owned(job)
        self.store.finish_job(owned.key, self.owner, lease_generation=owned.lease_generation,
                              error=str(error))

    def recover_expired(self) -> int:
        return self.store.recover_expired_jobs()

    def run_once(self, handler: Any) -> Job | None:
        job = self.claim()
        if job is None:
            return None
        stopped, errors = threading.Event(), []

        def heartbeat():
            # SQLite connections belong to their creating thread. Open a small
            # independent connection instead of sharing the campaign writer.
            import sqlite3
            db = sqlite3.connect(self.store.db_path, timeout=max(.1, self.lease_s / 4))
            try:
                while not stopped.wait(self.lease_s / 4):
                    now = time.time()
                    cursor = db.execute(
                        "UPDATE jobs SET lease_until=?,lease_heartbeat=? WHERE job_key=? "
                        "AND status='leased' AND lease_owner=? AND lease_generation=? AND lease_until>?",
                        (now + self.lease_s, now, job.key, self.owner, job.lease_generation, now),
                    )
                    if cursor.rowcount != 1:
                        db.rollback()
                        errors.append(LeaseLostError(job.key))
                        return
                    db.execute("UPDATE job_leases SET lease_until=? WHERE job_key=? AND lease_generation=?",
                               (now + self.lease_s, job.key, job.lease_generation))
                    db.commit()
            except Exception as exc:  # noqa: BLE001 - report thread failure to the owning worker.
                errors.append(exc)
            finally:
                db.close()

        thread = threading.Thread(target=heartbeat, name="fede-job-heartbeat", daemon=True)
        thread.start()
        try:
            try:
                result = handler(job)
            except Exception as exc:
                if not errors:
                    self.fail(job, repr(exc))
                raise
            if errors:
                raise LeaseLostError("heartbeat lost job ownership: " + job.key) from errors[0]
            self.complete(job, result if isinstance(result, Mapping) else {"value": result})
        finally:
            stopped.set()
            thread.join(timeout=max(1., self.lease_s / 4))
        return job


JobScheduler = Scheduler
