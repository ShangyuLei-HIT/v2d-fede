"""Single-Agent plans preserve the paired parent's physical matrix."""
import copy
import json
from pathlib import Path
import pytest

from fede.eal.comparison import validate_plan, build_comparison
from fede.eal.schema import sha256
from tools.fede.focused_parcel_rsi import focused_episodes, round_score


def cap_plan():
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/eal/aspire_cap_comparison_v1.json").read_text())
    config["agents"] = ["cap"]
    config["conditions"] = {"cap": config["conditions"]["cap"]}
    return build_comparison(config)[0]


def test_only_cap_has_exact_two_focused_and_72_formal_slots():
    plan = validate_plan(cap_plan())
    assert {row["agent"] for row in plan["episodes"]} == {"cap"}
    assert len(plan["episodes"]) == 72
    focused = copy.deepcopy(plan)
    scene = next(row for row in focused["scenes"] if row["scene_id"] == "logistics_sorting_s01")
    scene["work_order"]["targets"] = [{"entity_id": "parcel_020", "target_id": "parcel_020"}]
    assert len(focused_episodes(focused)) == 2
    assert len(plan["deployments"]) == 24 and len(plan["scenes"]) == 12


def test_75_percent_gate_requires_both_robots_and_keeps_invalid_in_denominator():
    rows = [{"episode_id": str(i), "agent": "cap", "valid_for_metrics": True, "task_success": True} for i in range(2)]
    assert round_score(rows, agents=("cap",))["target_met"]
    rows[1]["valid_for_metrics"] = False
    score = round_score(rows, agents=("cap",))
    assert score["success_rate"] == .5 and not score["target_met"]
    assert not round_score(rows[:1], agents=("cap",))["target_met"]


def test_rehashed_missing_or_duplicate_cap_slot_is_rejected():
    for mode in ("missing", "duplicate"):
        plan = cap_plan()
        if mode == "missing": plan["episodes"].pop()
        else: plan["episodes"][-1] = copy.deepcopy(plan["episodes"][0])
        plan["plan_hash"] = sha256({k:v for k,v in plan.items() if k != "plan_hash"})
        with pytest.raises(ValueError): validate_plan(plan)
