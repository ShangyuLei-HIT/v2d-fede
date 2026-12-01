"""Procedural occupancy maps must obey the runtime pixel-to-world contract."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fede.eal.scenes.catalog import ROOT
from fede.eal.scenes.validation import _map_world_to_pixel


def test_map_validation_rejects_inverse_even_when_sidecar_agrees():
    pixel_to_world = np.array([[.05, 0., -5.], [0., .05, -4.], [0., 0., 1.]])
    inverse = np.linalg.inv(pixel_to_world)
    geometry = {"resolution_m": .05, "origin_xy": [-5., -4.],
                "T_map_px": inverse.tolist()}
    with pytest.raises(ValueError, match="pixel-to-world affine scale"):
        _map_world_to_pixel(inverse, geometry)


@pytest.mark.parametrize("matrix,geometry,message", [
    ([[.05, 0., -5.], [0., .05, -3.], [0., 0., 1.]],
     {"resolution_m": .05, "origin_xy": [-5., -4.]}, "origin differs"),
    ([[.05, .05, -5.], [0., 0., -4.], [0., 0., 1.]],
     {"resolution_m": .05, "origin_xy": [-5., -4.]}, "scale differs"),
    ([[.05, 0., -5.], [0., .05, -4.], [0., 1., 1.]],
     {"resolution_m": .05, "origin_xy": [-5., -4.]}, "finite pixel-to-world"),
    ([[.05, 0., float("nan")], [0., .05, -4.], [0., 0., 1.]],
     {"resolution_m": .05, "origin_xy": [-5., -4.]}, "finite pixel-to-world"),
    ([[.05, 0., -5.], [0., .05, -4.], [0., 0., 1.]],
     {"resolution_m": 0., "origin_xy": [-5., -4.]}, "finite pixel-to-world"),
])
def test_map_validation_rejects_unusable_metric_affines(matrix, geometry, message):
    with pytest.raises(ValueError, match=message):
        _map_world_to_pixel(matrix, geometry)


def test_compiled_map_is_consumable_by_native_navigation(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.exists():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = """
import json,sys
from pathlib import Path
import numpy as np
from pxr import Gf,Usd,UsdGeom,UsdPhysics
from fede.eal.scenes.catalog import ROOT
from fede.eal.scenes.compiler import _map
from fede.eal.scenes.validation import _map_world_to_pixel
sys.path.insert(0,str(ROOT/'assets/real2sim/logistics_sorting_benchmark/src'))
from logistics_benchmark.runtime.helpers.navigation import pixel,route,world
from logistics_benchmark.runtime.primitives.observations import NavigationMap
stage=Usd.Stage.CreateInMemory()
UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
cube=UsdGeom.Cube.Define(stage,'/World/Obstacle')
cube.CreateSizeAttr(.6)
cube.AddTranslateOp().Set(Gf.Vec3d(1.,2.,.5))
UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
root=Path(sys.argv[1]);geometry=_map(stage,{'entities':[]},root)
with np.load(root/'map.npz') as artifact:
    matrix=artifact['T_map_px'];occupancy=artifact['occupancy']
navigation=NavigationMap(occupancy,matrix,float(np.linalg.norm(matrix[:2,0])))
assert abs(navigation.resolution-.05)<1e-10
assert np.allclose(world(navigation,(0,0)),[-.05,.95])
assert navigation.occupied[pixel(navigation,[1.,2.])]
start,goal=[.35,2.],[1.65,2.]
path=route(navigation,start,goal,.2)
assert path is not None
assert route(navigation,start,[1.,2.],.2) is None
assert route(navigation,start,[-20.,-20.],.2) is None
world_to_pixel=_map_world_to_pixel(matrix,geometry)
assert np.allclose(world_to_pixel@[1.,2.,1.],[21.,21.,1.])
print(json.dumps({'route_found':True,'colliding_goal_rejected':True,'off_grid_goal_rejected':True}))
"""
    result = subprocess.run(
        [str(sdk), "-c", script, str(tmp_path)], cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        capture_output=True, check=False, text=True,
    )
    (tmp_path / "navigation.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert json.loads(result.stdout.splitlines()[-1])["route_found"]


def test_independent_map_validation_distinguishes_apron_from_recess_hazard(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.exists():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = r'''
import json,sys
from pathlib import Path
import numpy as np
from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics
from fede.eal.scenes.compiler import _map
from fede.eal.scenes.validation import _expected_static_map_geometry
s=Usd.Stage.CreateInMemory()
def box(path,center,size):
    p=UsdGeom.Cube.Define(s,path);p.CreateSizeAttr(1.)
    p.AddTranslateOp().Set(Gf.Vec3d(*center));p.AddScaleOp().Set(Gf.Vec3d(*size))
    UsdPhysics.CollisionAPI.Apply(p.GetPrim())
    return p.GetPrim()
box('/World/Fixtures/floor/Main',[0,0,-.1],[10,10,.2])
apron=box('/World/IndustrialHall/FloorApronRight',[6.5,0,-.1+3e-9],[3,10,.2])
apron.CreateAttribute('eal:structural_role',Sdf.ValueTypeNames.String).Set('ground')
pit='/World/Fixtures/floor/CutFloor/Pit00Base'
box(pit,[-2,0,-.3],[1,1,.1])
crate='/World/Crate';box(crate,[2,0,.4],[.5,.5,.8])
dynamic=box('/World/Parcel',[3,2,.4],[.2,.2,.2]);UsdPhysics.RigidBodyAPI.Apply(dynamic)
box('/World/Robot/Link',[0,0,.8],[.2,.2,.2])
cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
def bounds(p):
    r=cache.ComputeWorldBound(p).ComputeAlignedRange()
    return [list(r.GetMin()),list(r.GetMax())]
expected,ground=_expected_static_map_geometry(s,bounds)
assert expected=={pit,crate},expected
ground=np.asarray(ground)
assert np.allclose([ground[:,0,:2].min(axis=0),ground[:,1,:2].max(axis=0)],[[-5,-5],[8,5]])
out=Path(sys.argv[1]);mapping=_map(s,{'entities':[]},out)
assert {r['prim_path'] for r in mapping['collision']}==expected
assert np.allclose(mapping['bounds_xy'],[[-5,-5],[8,5]])
data=np.load(out/'map.npz');inverse=np.linalg.inv(data['T_map_px'])
def occupied(xy):
    p=np.floor(inverse@[*xy,1.]).astype(int)
    return bool(data['occupancy'][p[1],p[0]])
assert occupied([-2,0]),'below-ground pit must remain a navigation hazard'
assert not occupied([6.5,0]),'positive-roundoff apron is walkable ground'
assert occupied([2,0]),'ordinary static obstacle must still block'
print(json.dumps({'pit_hazard_verified':True,'apron_free_verified':True,'complete_ground_bounds_verified':True}))
'''
    result = subprocess.run([str(sdk), "-c", script, str(tmp_path)], cwd=ROOT,
                            env=dict(os.environ, PYTHONPATH=str(ROOT / "src"),
                                     CUDA_VISIBLE_DEVICES="", PXR_WORK_THREAD_LIMIT="4"),
                            capture_output=True, check=False, text=True, timeout=60.)
    (tmp_path / "ground_and_pit_map.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert json.loads(result.stdout.splitlines()[-1])["pit_hazard_verified"]
