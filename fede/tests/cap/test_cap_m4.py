from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cap_runtime.campaign import CampaignLedger
from cap_runtime.export import export_robotwin_hdf5, xpolicylab_dataloader_smoke


def test_campaign_ledger_resume_keeps_finalized_bundle_immutable(tmp_path: Path):
    ledger = CampaignLedger(tmp_path)
    ledger.enqueue("run_attempt:at_0", {"episode_id": "ep_0"})
    first = ledger.claim("worker-0", lease_s=0.01)
    assert first is not None
    ledger.write_bundle("at_0", {"episode_id": "ep_0", "attempt_id": "at_0"})
    ledger.complete("run_attempt:at_0", "worker-0", {"attempt_id": "at_0"})
    assert ledger.finalized_attempt_ids() == ["at_0"]
    ledger.close()

    resumed = CampaignLedger(tmp_path)
    assert resumed.recover_expired() == 0
    assert resumed.claim("worker-1") is None
    with pytest.raises(RuntimeError, match="immutable bundle"):
        resumed.write_bundle("at_0", {"episode_id": "ep_0", "attempt_id": "changed"})
    resumed.close()


def test_xpolicylab_hdf5_loader_smoke(tmp_path: Path):
    pytest.importorskip("h5py")
    source = {
        "qpos": np.arange(15, dtype=np.float64).reshape(5, 3),
        "drive_pos": np.arange(15, dtype=np.float64).reshape(5, 3) + 0.1,
    }
    path = export_robotwin_hdf5(
        source,
        tmp_path / "attempt.h5",
        instructions=["move"],
        segments=[{"kind": "pre_failure", "tick0": 0, "tick1": 4}],
        failure={"type": "grasp_miss", "tick": 4},
        attempt_path="episodes/ep_0/attempts/at_0",
        provenance={"worker": "fake"},
    )
    report = xpolicylab_dataloader_smoke(path)
    assert report["schema"] == "xpolicylab.xspark.v1.0"
    assert report["rows"] == 4
    assert report["frequency"] == 15

    import h5py

    with h5py.File(path, "r") as handle:
        assert {"segments", "failure", "provenance", "drive_target"} <= set(handle["fede"])
        assert handle["fede"].attrs["attempt_path"] == "episodes/ep_0/attempts/at_0"


def test_m4_smoke_script_preserves_partial_and_resumes(tmp_path: Path):
    from tools.cap.run_m4_smoke import run

    summary = run(tmp_path / "m4", jobs=4)
    assert summary["all_jobs_finalized"]
    assert summary["unique_finalized_attempts"]
    assert summary["orchestrator_restarted"]
    assert summary["partial_bundles_preserved"]
    assert Path(tmp_path / "m4" / "summary.json").exists()
    on_disk = json.loads((tmp_path / "m4" / "summary.json").read_text())
    assert on_disk["done_jobs"] == 4
