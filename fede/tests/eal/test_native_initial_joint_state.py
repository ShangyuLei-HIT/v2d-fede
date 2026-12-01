"""CPU USD declaration checks; actual native reset needs its separate SDK probe."""
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "assets/real2sim/logistics_sorting_benchmark/src"))
from logistics_benchmark.runtime.backends.isaac_initial_state import author_initial_joint_state


def world():
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/Robot/pelvis").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    joints = {}
    for name in ("hip", "knee"):
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Robot/Joints/" + name)
        joint.CreateLowerLimitAttr(-90.)
        joint.CreateUpperLimitAttr(90.)
        joints[name] = str(joint.GetPath())
    return stage, {"articulation_root_prim": str(root.GetPath()), "joint_paths": joints,
                   "initial_joint_positions": {"hip": -.1, "knee": .3}}


def test_declared_source_initial_coordinates_are_authored_in_native_angular_units():
    stage, manifest = world()
    receipt = author_initial_joint_state(stage, manifest)
    assert receipt["phase"] == "before_first_physics_step"
    assert receipt["state_setters_during_execution"] is False
    for name, radians in manifest["initial_joint_positions"].items():
        prim = stage.GetPrimAtPath(manifest["joint_paths"][name])
        # The CPU compiler has no loaded PhysX schema registry; preserve the
        # authored token for the native app to resolve when it loads the USD.
        assert "PhysicsJointStateAPI:angular" in prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
        assert prim.GetAttribute("state:angular:physics:position").Get() == pytest.approx(math.degrees(radians), abs=2e-6)
        assert prim.GetAttribute("state:angular:physics:velocity").Get() == 0.
        assert not prim.GetAttribute("drive:angular:physics:targetPosition").IsAuthored()


@pytest.mark.parametrize("bad", ["missing_joint", "outside_limit", "nonfinite", "no_articulation"])
def test_bad_source_declarations_fail_before_any_joint_state_is_written(bad):
    stage, manifest = world()
    if bad == "missing_joint":
        manifest["joint_paths"]["knee"] = "/World/Missing"
    elif bad == "outside_limit":
        manifest["initial_joint_positions"]["knee"] = math.pi
    elif bad == "nonfinite":
        manifest["initial_joint_positions"]["knee"] = float("nan")
    else:
        stage.GetPrimAtPath(manifest["articulation_root_prim"]).RemoveAPI(UsdPhysics.ArticulationRootAPI)
    with pytest.raises(ValueError):
        author_initial_joint_state(stage, manifest)
    assert not stage.GetPrimAtPath(manifest["joint_paths"]["hip"]).GetAttribute("state:angular:physics:position")


def test_empty_source_initializer_keeps_default_body_path_unmodified():
    stage = Usd.Stage.CreateInMemory()
    assert author_initial_joint_state(stage, {})["status"] == "not_required"
    assert list(stage.Traverse()) == []


def test_compiler_persists_custom_frozen_stance_and_native_readback(tmp_path):
    import copy
    import json
    from fede.eal.scenes.compiler import compile_initial_joint_state

    stage, robot = world()
    robot["initial_joint_positions"]["hip"] = .17
    frozen = copy.deepcopy(robot)
    spec = {"embodiment": {"id": "g1_dex3"},
            "task_binding": {"native_manifest": {"robot": robot}}}
    receipt = compile_initial_joint_state(stage, spec, tmp_path)
    path = tmp_path / "custom_stance.usda"
    stage.GetRootLayer().Export(str(path))
    reopened = Usd.Stage.Open(str(path))
    assert robot == frozen
    assert receipt == json.loads((tmp_path / "native_initial_joint_state.json").read_text())
    assert receipt["state_setters_during_execution"] is False
    assert receipt["scope"] == "initial_construction_only_not_native_task_qualification"
    assert receipt["source_robot_manifest_sha256"].startswith("sha256:")
    for name, value in frozen["initial_joint_positions"].items():
        record = receipt["joints"][name]
        prim = reopened.GetPrimAtPath(record["prim_path"])
        assert prim.GetAttribute("state:angular:physics:position").Get() == record["authored_position_degrees"]
        assert prim.GetAttribute("state:angular:physics:position").Get() == pytest.approx(math.degrees(value), abs=2e-6)
        assert prim.GetAttribute("state:angular:physics:velocity").Get() == 0.
        assert record["native_dtype"] == "float32"


def test_compiler_initializer_leaves_other_embodiments_unchanged(tmp_path):
    from fede.eal.scenes.compiler import compile_initial_joint_state

    stage = Usd.Stage.CreateInMemory()
    assert compile_initial_joint_state(stage, {"embodiment": {"id": "pal_tiago_dual"}}, tmp_path) is None
    assert list(tmp_path.iterdir()) == [] and list(stage.Traverse()) == []


@pytest.mark.parametrize("mutation", ["position", "velocity", "schema", "receipt"])
def test_independent_static_startup_validator_rejects_edited_state(tmp_path, mutation):
    from fede.eal.scenes.compiler import compile_initial_joint_state
    from fede.eal.scenes.catalog import ROOT, file_hash
    from fede.eal.scenes.validation import _validate_declared_initial_joint_state

    stage, robot = world()
    source = ("assets/real2sim/logistics_sorting_benchmark/src/"
              "logistics_benchmark/runtime/backends/isaac_initial_state.py")
    spec = {"embodiment": {"id": "g1_dex3"}, "task_binding": {
        "native_manifest": {"robot": robot}, "source_files": {source: file_hash(ROOT / source)}}}
    receipt = compile_initial_joint_state(stage, spec, tmp_path)
    _validate_declared_initial_joint_state(stage, spec, receipt)
    prim = stage.GetPrimAtPath(robot["joint_paths"]["hip"])
    if mutation == "position":
        prim.GetAttribute("state:angular:physics:position").Set(0.)
    elif mutation == "velocity":
        prim.GetAttribute("state:angular:physics:velocity").Set(.01)
    elif mutation == "schema":
        prim.RemoveAppliedSchema("PhysicsJointStateAPI:angular")
    else:
        receipt["joints"]["hip"]["position_rad"] += .01
    with pytest.raises(ValueError, match="initial joint state"):
        _validate_declared_initial_joint_state(stage, spec, receipt)
