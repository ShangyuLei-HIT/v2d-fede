"""Future tote builds omit the workcell lift and preserve historical inputs."""
import copy
import json
from pathlib import Path

import pytest

from fede.eal.comparison import build_comparison
from fede.eal.scenes.compiler import compile_scene, require_tote_without_elevation
from fede.eal.scenes.tote import sample_scene
from fede.eal.scenes.tote_access import prepare_common_access_spec, original_inventory_fingerprint
from fede.eal.scenes.tote_full_shelf import prepare_full_shelf_spec
from fede.eal.scenes.tote_service_layout import _clutter_identity, prepare_service_layout_spec


def test_default_comparison_never_adds_a_tote_lift(monkeypatch):
    def forbidden(_spec):
        raise AssertionError("Future comparison called the historical lift constructor")

    monkeypatch.setattr("fede.eal.scenes.tote_lift.prepare_elevation_spec", forbidden)
    root = Path(__file__).resolve().parents[2]
    plan, specs = build_comparison(json.loads((root / "configs/eal/aspire_cap_comparison_v1.json").read_text()))
    for scene in plan["scenes"]:
        if scene["task"] != "tote_exchange":
            continue
        for identity in [scene["scene_id"], *(d["deployment_id"] for d in plan["deployments"]
                         if d["scene_id"] == scene["scene_id"])]:
            spec = specs[identity]
            require_tote_without_elevation(spec)
            binding = spec["task_binding"]
            native = binding["native_manifest"]
            assert not binding.get("elevation_station")
            assert not native.get("elevation_stations")
            assert not native["task_spec"].get("required_elevation_home")
            assert not native["task_spec"].get("required_elevation_guides_open")
            recipe = binding["common_access_workstations"]["service_layout_recipe"]
            assert recipe["layout_context"] == "floor_only_no_elevation"
            assert recipe["legacy_elevation_presets_used"] is False


@pytest.mark.parametrize("long", [False, True])
def test_floor_access_keeps_all_shelf_inventory_and_clutter_identity(monkeypatch, long):
    # These seeds have historical lift-specific presets. The new world must
    # compute its own reservations rather than reuse their old measurements.
    seed = 18050593391039235746 if long else 11093987241386104574
    spec = sample_scene(seed=seed, profile="randomized", split="test")
    if long:
        spec = prepare_full_shelf_spec(spec)
    before = copy.deepcopy(spec)
    result = prepare_common_access_spec(spec)
    assert spec == before
    assert original_inventory_fingerprint(spec["task_binding"]["native_manifest"]) == original_inventory_fingerprint(
        result["task_binding"]["native_manifest"])
    # Common-access construction reserves new fixed fixtures before freezing
    # clutter. The following service-layout pass must keep that roster intact.
    with monkeypatch.context() as temporary:
        temporary.setattr("fede.eal.scenes.tote_service_layout.prepare_service_layout_spec", copy.deepcopy)
        before_service = prepare_common_access_spec(spec)
    assert _clutter_identity(before_service) == _clutter_identity(prepare_service_layout_spec(before_service))
    require_tote_without_elevation(result)
    assert "elevation_station_sweep" not in result["task_binding"]
    assert prepare_common_access_spec(result) == result


@pytest.mark.parametrize("declaration", ["binding", "native", "home", "guides", "entity", "initial"])
def test_compiler_rejects_new_lift_spec_before_creating_output(tmp_path, declaration):
    spec = sample_scene(seed=20261025, profile="randomized", split="test")
    binding = spec["task_binding"]
    if declaration == "binding":
        binding["elevation_station"] = {"station_id": "shelf_lift"}
    elif declaration == "native":
        binding["native_manifest"]["elevation_stations"] = {"shelf_lift": {}}
    elif declaration in {"home", "guides"}:
        key = "required_elevation_home" if declaration == "home" else "required_elevation_guides_open"
        binding["native_manifest"]["task_spec"][key] = True
    elif declaration == "entity":
        spec["entities"][0]["prim_path"] = "/World/Task/Elevation/shelf_lift/deck"
    else:
        spec["initialization"]["video_machine_initial_states"] = {"shelf_lift": 0.}
    original = copy.deepcopy(spec)
    target = tmp_path / "new_scene"
    with pytest.raises(ValueError, match="elevation"):
        compile_scene(spec, target)
    assert not target.exists() and not target.with_name("new_scene.partial").exists()
    assert spec == original


def test_stage_gate_rejects_inherited_lift_but_allows_robot_torso():
    pytest.importorskip("pxr")
    from pxr import Usd

    spec = {"task": {"id": "tote_exchange"}}
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/Robot/torso_lift_joint", "PhysicsPrismaticJoint")
    require_tote_without_elevation(spec, stage)
    stage.DefinePrim("/World/Task/Elevation/shelf_lift", "Xform")
    with pytest.raises(ValueError, match="USD contains removed elevation"):
        require_tote_without_elevation(spec, stage)

