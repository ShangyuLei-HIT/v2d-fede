"""Protocol revision preserves native tasks and excludes only measured waits."""
import copy
import json
from pathlib import Path

import pytest

from tools.fede.prepare_provider_wait_campaign import compatible_comparison, updated_plan


def test_new_wait_contract_preserves_frozen_task_scene_token_and_action_limits():
    prior = Path("runs/eal_cap_parcel020_rsi_20261027_v2")
    if not (prior / "execution_tree.json").exists():
        pytest.skip("preserved local development campaign unavailable")
    old = json.loads((prior / "source_plan.json").read_text())
    before = copy.deepcopy(old)
    tree = json.loads((prior / "execution_tree.json").read_text())["tree"]
    comparison, _ = compatible_comparison(tree)
    new = updated_plan(old, finalize_seconds=1800, comparison=comparison)
    assert old == before
    assert new["plan_hash"] != old["plan_hash"]
    assert new["config"]["provider_wait_policy"] == {"mode": "exclude_from_execution_wall_v1"}
    assert new["config"]["shared_budget"]["finalize_wall_seconds"] == 1800
    for a, b in zip(old["deployments"], new["deployments"], strict=True):
        for key in a.keys() - {"budget"}:
            assert a[key] == b[key]
        for key in a["budget"].keys() - {"finalize_wall_seconds", "process_wall_seconds"}:
            assert a["budget"][key] == b["budget"][key]
        assert b["budget"]["provider_wait_policy"] == new["config"]["provider_wait_policy"]
    for a, b in zip(old["scenes"], new["scenes"], strict=True):
        assert a["work_order"] == b["work_order"]
        assert a["scene_spec_hash"] == b["scene_spec_hash"]
    assert len(new["episodes"]) == len(old["episodes"])

