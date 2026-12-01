"""Cross-check authored scene/task contracts; these tests do not run Isaac."""

import json
from pathlib import Path

import pytest

from fede.eal.tasks import TOTE_VARIANTS, get_task_spec, validate_scene_binding
from fede.robots.registry import require_robot_capabilities


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("variant", list(TOTE_VARIANTS))
def test_each_installed_scene_has_matching_inventory_and_containment_geometry(variant):
    manifest = json.loads((ROOT / "assets/real2sim/tote_exchange" / variant / "manifest.json").read_text())
    result = validate_scene_binding(manifest)
    assert result["valid"], result["errors"]
    assert result["native_execution_verified"] is False
    assert manifest["task_spec"]["required_robot_capabilities"] == get_task_spec()["required_robot_capabilities"]


@pytest.mark.parametrize("robot_id", ["g1_dex3", "unitree_g1", "pal_tiago_dual"])
def test_bimanual_hands_and_parallel_grippers_are_both_declared_compatible(robot_id):
    profile = require_robot_capabilities(robot_id, get_task_spec()["required_robot_capabilities"],
                                         root=ROOT, require_usd=False)
    assert profile["id"] == robot_id


@pytest.mark.parametrize("robot_id", ["aloha", "unitree_h1", "hello_robot_stretch_3", "franka_fr3"])
def test_catalogue_membership_does_not_make_incompatible_robot_suitable_for_tote_exchange(robot_id):
    with pytest.raises(ValueError, match="lacks capabilities"):
        require_robot_capabilities(robot_id, get_task_spec()["required_robot_capabilities"],
                                   root=ROOT, require_usd=False)
