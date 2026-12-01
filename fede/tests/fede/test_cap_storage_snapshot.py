from __future__ import annotations

import csv
import json
import os

from tools.fede.build_cap_inventory import build_inventory
from tools.fede.snapshot_cap_storage import snapshot_storage


def test_storage_snapshot_excludes_symlink_targets_and_exposes_hardlink_accounting(tmp_path):
    root = tmp_path / "formal"
    native = root / "validation/native"
    native.mkdir(parents=True)
    file = native / "frame.dat"
    file.write_bytes(b"x" * 4096)
    os.link(file, native / "same_inode.dat")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "excluded.dat").write_bytes(b"z" * 8192)
    (root / "linked_directory").symlink_to(outside, target_is_directory=True)
    index = root / "reports/global_trajectory_inventory.csv"
    index.parent.mkdir()
    with index.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("entity_kind", "source_path", "physical_episode_id", "execution_role", "experiment_scope"))
        writer.writeheader()
        writer.writerow({"entity_kind": "attempt_segment", "source_path": str(native), "physical_episode_id": "fixture-root"})
    result = snapshot_storage(root)
    assert result["account_available_bytes"] is None and result["actual_platform_quota_known"] is False
    assert result["gpu_time_seconds"] is None
    assert result["totals"]["regular_file_entries"] == 3  # two paths plus the inventory CSV
    assert result["totals"]["regular_unique_inodes"] == 2
    assert result["totals"]["hardlink_duplicate_entries"] == 1
    assert result["totals"]["symlink_entries"] == 1
    assert result["by_native_attempt"][0]["stats"]["apparent_bytes"] == 8192
    assert result["totals"]["apparent_bytes"] == 8192 + index.stat().st_size
    assert result["totals"]["allocated_bytes_by_path"] >= result["totals"]["allocated_bytes_unique_inodes"]


def test_global_costs_do_not_invent_gpu_time_storage_or_account_quota(tmp_path):
    root = tmp_path / "formal"
    root.mkdir()
    build_inventory(root)
    costs = json.loads((root / "reports/global_costs.json").read_text())
    assert costs["gpu_time_seconds"] is None and costs["storage_snapshot"] is None
    snapshot_storage(root)
    build_inventory(root)
    costs = json.loads((root / "reports/global_costs.json").read_text())
    assert costs["storage_snapshot"]["account_available_bytes"] is None
    assert costs["storage_snapshot"]["totals"]["apparent_bytes"] > 0
