#!/usr/bin/env python3
"""Exercise resumable multi-worker and XPolicyLab export contracts offline.

This is a deterministic contract smoke, not RoboTwin performance evidence. It
deliberately leaves one ``.part`` bundle, simulates a worker and orchestrator
interruption, then resumes from the SQLite lease ledger.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cap_runtime.campaign import CampaignLedger
from cap_runtime.export import export_robotwin_hdf5, xpolicylab_dataloader_smoke


def run(output: Path, *, jobs: int = 8) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    ledger = CampaignLedger(output / "campaign")
    for index in range(jobs):
        ledger.enqueue(
            f"run_attempt:at_{index:04d}",
            {"episode_id": f"ep_{index:04d}", "task": "fake", "seed": index},
        )

    # Worker 0 is interrupted after claiming and writing an unfinished part.
    interrupted = ledger.claim("worker-0", lease_s=0.01)
    if interrupted is None:  # pragma: no cover - defensive
        raise RuntimeError("worker-0 failed to claim a smoke job")
    interrupted_id = interrupted["job_key"].split(":", 1)[1]
    ledger.write_bundle(
        interrupted_id,
        {**interrupted["payload"], "attempt_id": interrupted_id},
        simulate_interrupt=True,
    )
    # Another worker completes one independent job before the orchestrator is
    # stopped.  Its FINALIZED marker is immutable across the restart.
    completed_before_restart = ledger.claim("worker-1", lease_s=60)
    if completed_before_restart is None:  # pragma: no cover - defensive
        raise RuntimeError("worker-1 failed to claim a smoke job")
    before_id = completed_before_restart["job_key"].split(":", 1)[1]
    ledger.write_bundle(
        before_id,
        {**completed_before_restart["payload"], "attempt_id": before_id},
    )
    ledger.complete(
        completed_before_restart["job_key"],
        "worker-1",
        {"attempt_id": before_id, "status": "finalized"},
    )
    # Let worker-0's short lease expire only after worker-1 has taken a
    # different job.  The partial directory is therefore retained for the
    # retry rather than accidentally being finalized by the second worker.
    time.sleep(0.02)
    ledger.close()  # orchestrator interruption; SQLite WAL remains durable

    resumed = CampaignLedger(output / "campaign")
    expired = resumed.recover_expired()
    while True:
        job = resumed.claim("worker-resume", lease_s=60)
        if job is None:
            break
        base_id = job["job_key"].split(":", 1)[1]
        attempt_id = f"{base_id}.retry1" if base_id == interrupted_id else base_id
        resumed.write_bundle(
            attempt_id,
            {**job["payload"], "attempt_id": attempt_id},
        )
        resumed.complete(
            job["job_key"],
            "worker-resume",
            {"attempt_id": attempt_id, "status": "finalized"},
        )
    rows = resumed.rows()
    finalized = resumed.finalized_attempt_ids()
    partials = sorted(
        str(path.relative_to(output / "campaign"))
        for path in (output / "campaign").glob("episodes/*/attempts/.*.part")
    )

    stream = {
        "tick": np.arange(5, dtype=np.int64),
        "seg": np.zeros(5, dtype=np.uint8),
        "qpos": np.arange(15, dtype=np.float64).reshape(5, 3),
        "drive_pos": np.arange(15, dtype=np.float64).reshape(5, 3) + 0.25,
        "qvel": np.zeros((5, 3), dtype=np.float64),
        "drive_vel": np.zeros((5, 3), dtype=np.float64),
        "qf": np.zeros((5, 3), dtype=np.float64),
    }
    hdf5_path = output / "robotwin_cap.h5"
    hdf5_result: dict[str, object]
    try:
        export_robotwin_hdf5(
            stream,
            hdf5_path,
            attempt_id="at_hdf5_smoke",
            instructions=["move the object"],
            segments=[{"kind": "pre_failure", "tick0": 0, "tick1": 4, "attempt_id": "at_hdf5_smoke"}],
            failure={"type": "none", "stage": "none"},
            attempt_path="episodes/ep_hdf5/attempts/at_hdf5_smoke",
            provenance={"scope": "fake", "source": "run_m4_smoke"},
        )
        hdf5_result = xpolicylab_dataloader_smoke(hdf5_path)
    except RuntimeError as exc:
        if "h5py" not in str(exc):
            raise
        hdf5_result = {"status": "skipped", "reason": str(exc)}

    done = [row for row in rows if row["status"] == "done"]
    result = {
        "schema": "cap.m4.smoke.v1",
        "jobs": jobs,
        "done_jobs": len(done),
        "all_jobs_finalized": len(done) == jobs,
        "unique_finalized_attempts": len(finalized) == jobs,
        "finalized_attempt_ids": finalized,
        "partial_bundles_preserved": partials,
        "worker_killed": {"owner": "worker-0", "job": interrupted_id},
        "orchestrator_restarted": True,
        "expired_leases_recovered": expired,
        "hdf5": hdf5_result,
        "hdf5_path": str(hdf5_path) if hdf5_path.exists() else None,
        "evidence_scope": "fake ledger/world; no RoboTwin claim",
    }
    (output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    resumed.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/test/cap-m4"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.output, jobs=max(2, args.jobs)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
