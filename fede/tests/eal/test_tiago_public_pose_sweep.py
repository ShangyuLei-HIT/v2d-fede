"""Cargo privacy and conservative cavity protection for the CPU pose guard."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fcl")
pytest.importorskip("pxr")

from pxr import Usd, UsdGeom

from fede.eal.tiago_kinematics import TiagoKinematics
from tools.audit_tiago_public_pose_sweep import actor_pose, audit, public_obstacles

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml"
PROFILE = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())


def actor():
    joints = {name: float(np.clip(0., *entry["control_limits"])) for name, entry in PROFILE["joints"].items()}
    return {"joint_names": list(joints), "joint_positions": list(joints.values()),
        "odometry": {"position_xyz": [0., 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]}}


def public_cavity(tmp_path, position):
    path = tmp_path / "public.usda"
    stage = Usd.Stage.CreateNew(str(path))
    prim = UsdGeom.Xform.Define(stage, "/World/NominalEmptyTote")
    prim.AddTranslateOp().Set(tuple(position))
    stage.GetRootLayer().Save()
    return path, {"fixtures": [], "nominal_totes": [{"id": "nominal", "prim_path": str(prim.GetPath()),
        "position_xyz": list(position)}], "bin_geometry": {"nominal": {"interior_half_extents": [.08, .08, .08]}}}


def test_actor_boundary_rejects_private_facts_even_with_valid_encoders():
    value = actor()
    value["world_fact"] = {"products": {"secret": {"position": [0, 0, 1]}}}
    with pytest.raises(ValueError, match="actor-only"):
        actor_pose(value)


def test_public_projection_rejects_product_paths_before_query(tmp_path):
    scene, public = public_cavity(tmp_path, [4., 4., 1.])
    public["fixtures"] = [{"id": "secret", "prim_path": "/World/Task/Products/secret"}]
    with pytest.raises(ValueError, match="Cargo geometry"):
        public_obstacles(scene, public)


def test_unknown_goods_cavity_blocks_source_arm_without_parcel_geometry(tmp_path):
    sample = actor()
    joints, base = actor_pose(sample)
    frames = TiagoKinematics(SOURCE, PROFILE).frames(joints, base)
    scene, public = public_cavity(tmp_path, frames["arm_left_3_link"][:3, 3])
    result = audit(sample, public, scene=scene, source=SOURCE, profile=PROFILE, dock_xy=[.01, 0.], samples=2)
    assert result["source_part_count"] == 19
    assert not result["all_sampled_clear"]
    assert any(hit["public_obstacle"] == "unknown_goods_protected_cavity:nominal"
        for row in result["samples"] for hit in row["contacts"])
    assert result["runtime_cargo_fields_accessed"] == []
    assert all(item["prim_path"] == "/World/NominalEmptyTote" for item in result["queried_public_geometry"])


def test_distant_unknown_goods_cavity_does_not_block_fixed_source_q_sweep(tmp_path):
    scene, public = public_cavity(tmp_path, [4., 4., 1.])
    result = audit(actor(), public, scene=scene, source=SOURCE, profile=PROFILE, dock_xy=[.1, 0.], samples=3)
    assert result["all_sampled_clear"]
    assert result["maximum_translation_step_m"] == pytest.approx(.05)
    assert not result["native_verified"]
