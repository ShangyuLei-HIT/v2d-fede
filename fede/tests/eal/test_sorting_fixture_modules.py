"""Functional module dimensions and native device frames stay coupled."""
from pathlib import Path
import json
import os
import subprocess

import numpy as np
import pytest

from fede.eal.scenes.catalog import load_source
from fede.eal.scenes.sorting import sample_scene
from fede.eal.scenes.sorting_fixtures import extension_points


def test_end_extrusion_preserves_cross_section_and_continuous_module_seams():
    source = np.array([[x, y, z] for x in (-.3, .3) for y in (-1., 1.) for z in (.6, .635)])
    first = extension_points(source, axis=1, length=.04)
    second = extension_points(source, axis=1, length=.04, offset=.04)
    assert np.allclose(first[4:], second[:4])
    assert np.ptp(first[:, 0]) == pytest.approx(.6)
    assert np.ptp(first[:, 2]) == pytest.approx(.035)
    assert np.ptp(first[:, 1]) == pytest.approx(.04)
    assert np.array_equal(source, np.array([[x, y, z] for x in (-.3, .3) for y in (-1., 1.) for z in (.6, .635)]))


def test_inclined_extension_keeps_slope_and_rejects_an_ambiguous_end_face():
    points = np.array([[x, y, .6+.0375*y+z] for x in (-.3, .3) for y in (-1., 1.) for z in (0., .035)])
    extension = extension_points(points, axis=1, length=.2, slope=.0375)
    assert np.allclose(extension[4:]-extension[:4], [0., .2, .0075])
    with pytest.raises(ValueError, match="quadrilateral"):
        extension_points(points, axis=1, length=.2, normal=[1., 1., 1.])


def test_functional_dimensions_and_conveyor_exit_use_the_same_extension():
    _, original = load_source("logistics_sorting")
    seen = {name: set() for name in ("feed_trough", "belt_platform", "reject_tray")}
    dimensions = {name: set() for name in seen}
    for seed in range(40, 60):
        spec = sample_scene(seed=seed, profile="clean", split="test")
        families = spec["task_binding"]["functional_fixture_families"]
        native = spec["task_binding"]["native_manifest"]
        for name, family in families.items():
            seen[name].add(family["family_id"])
            dimensions[name].add(tuple(family["functional_dimensions_m"][:2]))
            assert family["native_qualified"] is False
        belt = native["logistics_cycle"]["conveyor"]
        extension = families["belt_platform"]["extension_m"]
        assert belt["bounds"][1][1] == pytest.approx(original["logistics_cycle"]["conveyor"]["bounds"][1][1]+extension)
        assert belt["exit_coordinate"]-belt["bounds"][1][1] == pytest.approx(.04)
        assert belt["local_exit_coordinate"]-belt["local_bounds"][1][1] == pytest.approx(.04)
        reject = native["logistics_cycle"]["reject_area"]
        assert reject["local_bounds"][1][0]-reject["local_bounds"][0][0] == pytest.approx(families["reject_tray"]["functional_dimensions_m"][0])
    assert all(values == {"single_module", "double_module"} for values in seen.values())
    assert all(len(values) == 20 for values in dimensions.values())


def test_real_usd_modules_preserve_all_source_mesh_buffers_and_physics(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.is_file():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = tmp_path / "check.py"
    script.write_text('''
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from fede.eal.scenes.catalog import load_source
from fede.eal.scenes.sorting import sample_scene
from fede.eal.scenes.sorting_fixtures import compile_families, validate_families
root,_=load_source('logistics_sorting')
baseline=Usd.Stage.Open(str(root/'scene.usda'))
stage=Usd.Stage.Open(baseline.GetRootLayer(), Sdf.Layer.CreateAnonymous())
stage.SetEditTarget(stage.GetSessionLayer())
spec=sample_scene(seed=23001,profile='randomized',split='test')
for transform in spec['task_binding']['station_transforms'].values():
    transform.update(translation=[0.,0.],yaw=0.,height_delta=0.,pitch_rad=0.)
buffers={str(p.GetPath()): {name:str(p.GetAttribute(name).Get())
         for name in ('points','faceVertexCounts','faceVertexIndices','normals','primvars:st')}
         for p in baseline.Traverse() if p.IsA(UsdGeom.Mesh)}
report=compile_families(stage,spec)
assert validate_families(stage,baseline,spec)['status']=='passed'
for path,values in buffers.items():
    assert {name:str(stage.GetPrimAtPath(path).GetAttribute(name).Get()) for name in values}==values
assert len(report['components'])>=10 and len(report['rigid_moves'])>=8
moving=[row for row in report['components'] if row['surface_velocity_parent']]
assert moving
for row in moving:
    parent=stage.GetPrimAtPath(row['surface_velocity_parent'])
    assert parent.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.RigidBodyAPI(parent).GetKinematicEnabledAttr().Get()
path=report['components'][0]['path']; prim=stage.GetPrimAtPath(path)
offset=prim.GetAttribute('physxCollision:contactOffset'); original_offset=offset.Get(); offset.Set(.1)
assert any('contact_parameters_changed' in e for e in validate_families(stage,baseline,spec)['errors'])
offset.Set(original_offset)
UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
assert validate_families(stage,baseline,spec)['status']=='failed'
UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True)
mesh=UsdGeom.Mesh(prim); points=mesh.GetPointsAttr().Get(); points[0]+=Gf.Vec3f(0,0,.02); mesh.GetPointsAttr().Set(points)
assert any('geometry_changed' in e for e in validate_families(stage,baseline,spec)['errors'])
print('source buffers preserved; modules, kinematic parent, collision and geometry negative cases verified')
''')
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([str(sdk), str(script)], cwd=root,
                            env=dict(os.environ, PYTHONPATH=str(root / "src"), CUDA_VISIBLE_DEVICES="", PXR_WORK_THREAD_LIMIT="4"),
                            capture_output=True, text=True, timeout=90, check=False)
    (tmp_path / "sdk_check.log").write_text(result.stdout+result.stderr)
    assert result.returncode == 0, result.stdout+result.stderr
