"""Natural fixture families are explicit development candidates, never resized meshes."""

import json
import random

import pytest

from fede.eal.cli import build_parser
from fede.eal.scenes.catalog import CONFIG_ROOT, load_source
from fede.eal.scenes.cli import _check_modes
from fede.eal.scenes.clutter import _footprint, _overlaps
from fede.eal.scenes.fixture_skus import (
    destination_binding,
    sample_dispatch_family,
    sha256,
    verify_asset_closure,
)
from fede.eal.scenes.generator import sample_scene


@pytest.mark.parametrize(
    "seed,family", [(23001, "packing_c02"), (23002, "source"), (23003, "packing_c01")]
)
def test_explicit_named_stream_selects_each_family_and_reserves_actual_table(seed, family):
    spec = sample_scene(task="tote_exchange", seed=seed, profile="fixture_sku_cpu_dev")
    assert spec["task_binding"]["fixture_sku"]["family_id"] == family
    native = spec["task_binding"]["native_manifest"]
    table = next(f for f in native["fixtures"] if f["id"] == "DispatchTable")
    import math

    bounds = _footprint(
        table["position_xyz"], table["dimensions_xyz"], math.radians(table["yaw_degrees"])
    )
    clutter = [e for e in spec["entities"] if e["geometry"].get("simready_clutter")]
    assert len(clutter) >= 3
    assert all(not _overlaps(e["geometry"]["bounds_xy"], bounds, 0.25) for e in clutter)
    assert len({e["geometry"]["category"] for e in clutter}) >= 3
    assert "label_surface_world_y_m" not in native["regions"]["old_tote_destination"]
    catalog = json.loads((CONFIG_ROOT / "clutter_catalog.json").read_text())
    assert catalog["profile_counts"]["fixture_sku_cpu_dev"] == catalog["profile_counts"]["randomized"]


@pytest.mark.parametrize("profile", ["clean", "randomized", "stress"])
def test_absent_family_parameter_preserves_legacy_rng(profile):
    rng = random.Random(41)
    before = rng.getstate()
    assert sample_dispatch_family({}, rng, {}, profile=profile, split="dev") is None
    assert rng.getstate() == before


@pytest.mark.parametrize("profile", ["clean", "randomized", "stress"])
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_standard_profiles_have_distinct_natural_candidate_dimensions(profile, split):
    from fede.eal.scenes.catalog import load_profile

    parameters, _ = load_profile(profile, split)
    _, original = load_source("tote_exchange")
    import copy

    observed = {}
    for seed in range(12):
        native = copy.deepcopy(original)
        family = sample_dispatch_family(native, random.Random(seed), parameters,
                                        profile=profile, split=split)
        table = next(item for item in native["fixtures"] if item["id"] == "DispatchTable")
        observed[family["family_id"]] = table["dimensions_xyz"]
        assert family["native_qualified"] is False
        assert native["regions"]["old_tote_destination"]["half_extents_xyz"] == original["regions"]["old_tote_destination"]["half_extents_xyz"]
    assert set(observed) == {"source", "packing_c02"}
    assert abs(observed["source"][0] - observed["packing_c02"][0]) > .5
    assert abs(observed["source"][1] - observed["packing_c02"][1]) > .4


@pytest.mark.parametrize("task,split", [("logistics_sorting", "dev"), ("tote_exchange", "train"), ("tote_exchange", "test")])
def test_development_profile_cannot_enter_other_task_or_split(task, split, tmp_path):
    with pytest.raises(ValueError, match="only for tote_exchange/dev"):
        sample_scene(task=task, seed=23001, profile="fixture_sku_cpu_dev", split=split)
    args = build_parser().parse_args([
        "scene-build", "--task", task, "--split", split,
        "--randomization-profile", "fixture_sku_cpu_dev", "--output", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="only for tote_exchange/dev"):
        _check_modes(args)


def test_cli_accepts_explicit_tote_development_profile(tmp_path):
    args = build_parser().parse_args([
        "scene-build", "--task", "tote_exchange", "--split", "dev",
        "--randomization-profile", "fixture_sku_cpu_dev", "--output", str(tmp_path),
    ])
    assert _check_modes(args) == "procedural"
    assert args.qualification == "diagnostic"


def test_real_support_binding_changes_size_without_changing_task_acceptance():
    catalog = json.loads((CONFIG_ROOT / "fixture_skus.experimental.json").read_text())
    _, native = load_source("tote_exchange")
    old = native["regions"]["old_tote_destination"]
    measurements = []
    for entry in catalog["assets"].values():
        result = destination_binding(native, entry["geometry"])
        assert result["whole_tote_and_acceptance_region_inside_support"]
        for key in ("half_extents_xyz", "support_front_margin_m", "code", "support_prim_path"):
            assert result["region"][key] == old[key]
        measurements.append(entry["geometry"]["dimensions_m"])
    assert abs(measurements[0][0] - measurements[1][0]) > 0.5
    assert abs(measurements[0][1] - measurements[1][1]) > 0.4
    assert catalog["production_enabled"] is False
    assert all(entry["native_qualified"] is False for entry in catalog["assets"].values())


def test_standard_candidate_switch_is_enforced_without_claiming_global_qualification(tmp_path, monkeypatch):
    catalog = json.loads((CONFIG_ROOT / "fixture_skus.experimental.json").read_text())
    catalog["standard_candidate_generation_enabled"] = False
    (tmp_path / "fixture_skus.experimental.json").write_text(json.dumps(catalog))
    monkeypatch.setattr("fede.eal.scenes.catalog.CONFIG_ROOT", tmp_path)
    with pytest.raises(ValueError, match="candidate generation is disabled"):
        sample_dispatch_family({}, random.Random(1), {"dispatch_table_families": ["source"]},
                               profile="randomized", split="test")


def test_raw_closure_detects_changed_bytes_and_omitted_assets(tmp_path):
    usd, texture = tmp_path / "asset.usda", tmp_path / "color.png"
    usd.write_bytes(b"#usda 1.0\n")
    texture.write_bytes(b"frozen texture bytes")
    expected = {p.name: sha256(p) for p in (usd, texture)}
    assert verify_asset_closure(usd, expected)
    with pytest.raises(ValueError, match="file set changed"):
        verify_asset_closure(usd, {usd.name: expected[usd.name]})
    texture.write_bytes(b"changed texture bytes")
    with pytest.raises(ValueError, match="bytes changed"):
        verify_asset_closure(usd, expected)
