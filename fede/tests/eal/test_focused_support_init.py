import json
from pathlib import Path

import pytest

from tools.fede.prepare_parcel020_support import centered_support_spec


@pytest.mark.parametrize("support_id", ["parcel_003", "parcel_004"])
def test_background_support_correction_preserves_target_and_physical_contracts(support_id):
    path = Path("runs/eal_cap_aspire_full_rsi_20261026_v4/scene_deployments/logistics_sorting_s01__pal_tiago_dual/scene_spec.json")
    if not path.exists():
        pytest.skip("preserved development source unavailable")
    original = json.loads(path.read_text())
    changed, lineage = centered_support_spec(original, support_id=support_id)
    assert lineage["target_parcel020_unchanged"]
    assert not lineage["native_stability_verified"]
    assert changed["split"] == original["split"]
    for key in ("initialization", "physics", "inventory", "task", "embodiment"):
        assert changed[key] == original[key]
    assert [p for p in changed["entities"] if p["entity_id"] != "parcel_021"] == [
        p for p in original["entities"] if p["entity_id"] != "parcel_021"]
    packing = changed["task_binding"]["packing"]["parcels"]
    assert packing["parcel_021"]["packed_source_position"][:2] == packing[support_id]["packed_source_position"][:2]
    assert packing["parcel_021"]["clearance_m"] == lineage["before"]["clearance_m"]
    assert changed["task_binding"]["native_manifest"]["robot"] == original["task_binding"]["native_manifest"]["robot"]
