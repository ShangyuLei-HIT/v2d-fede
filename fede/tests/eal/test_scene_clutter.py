"""Clutter is physical, seeded, heterogeneous and present in every profile."""

import json
from itertools import combinations

import pytest

from fede.eal.scenes.catalog import CONFIG_ROOT
from fede.eal.scenes.clutter import _overlaps
from fede.eal.scenes.generator import sample_scene


def clutter(spec):
    return [e for e in spec["entities"] if e["geometry"].get("simready_clutter")]


@pytest.mark.parametrize("task", ["tote_exchange", "logistics_sorting"])
@pytest.mark.parametrize("profile", ["clean", "randomized", "stress"])
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_every_profile_has_seeded_heterogeneous_physical_clutter(task, profile, split):
    first = sample_scene(task=task, seed=23002, profile=profile, split=split)
    repeated = sample_scene(task=task, seed=23002, profile=profile, split=split)
    refreshed = sample_scene(task=task, seed=23003, profile=profile, split=split)
    items = clutter(first)
    assert items == clutter(repeated)
    assert items != clutter(refreshed)
    assert len({e["geometry"]["category"] for e in items}) >= 3
    floor = first["task_binding"]["clutter"]["floor_bounds_xy"]
    for e in items:
        assert not e["physics"]["dynamic"]
        assert e["physics"]["collision"] == "original_visible_triangle_meshes"
        box = e["geometry"]["bounds_xy"]
        assert all(floor[0][i] <= box[0][i] < box[1][i] <= floor[1][i] for i in range(2))
        assert e["entity_id"] in first["role_bindings"]["distractors"]
    assert all(
        not _overlaps(a["geometry"]["bounds_xy"], b["geometry"]["bounds_xy"], 0.25)
        for a, b in combinations(items, 2)
    )


def test_asset_partitions_are_disjoint_and_every_category_available():
    catalog = json.loads((CONFIG_ROOT / "clutter_catalog.json").read_text())
    sets = {
        split: {a["asset_id"] for a in catalog["entries"] if a["split"] == split}
        for split in ["train", "dev", "test"]
    }
    assert all(not (a & b) for a, b in combinations(sets.values(), 2))
    for split in sets:
        assert {a["category"] for a in catalog["entries"] if a["split"] == split} == {
            "chair",
            "cart",
            "rack",
            "table",
            "forklift",
            "drum",
            "waste_bin",
        }
    for asset in catalog["entries"]:
        assert asset["dependencies"][asset["relative_path"]] == asset["sha256"]
        assert asset["up_axis"] == "Z"
        assert all(0 < value < 8 for value in asset["dimensions_m"])
        assert asset["mesh_count"] > 0


def test_clutter_does_not_consume_layout_or_inventory_streams():
    from unittest.mock import patch

    with patch("fede.eal.scenes.clutter.sample_clutter"):
        bare = sample_scene(task="tote_exchange", seed=23002)
    dressed = sample_scene(task="tote_exchange", seed=23002)
    assert (
        bare["task_binding"]["station_transforms"] == dressed["task_binding"]["station_transforms"]
    )
    assert bare["inventory"] == dressed["inventory"]
    assert bare["task_binding"]["native_manifest"] == dressed["task_binding"]["native_manifest"]
