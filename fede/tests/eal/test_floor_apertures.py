from pathlib import Path
import os
import subprocess

import numpy as np
import pytest

from fede.eal.scenes.floor_apertures import partition_floor, polygon_area


FLOOR = [[-5., -5.], [5., -5.], [5., 5.], [-5., 5.]]
HOLES = [{"station": "feed_trough", "polygon_xy": [[-2., -1.], [0., -1.], [0., 1.], [-2., 1.]],
          "bottom_z_m": -.22},
         {"station": "belt_platform", "polygon_xy": [[1., 0.], [2., -1.], [3., 0.], [2., 1.]],
          "bottom_z_m": -.16}]


def contains(polygon, point):
    # Independent winding-number test, including the boundary.
    angle = 0.
    vertices = np.asarray(polygon) - point
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        angle += np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
    return abs(angle) > np.pi


def test_multiple_rotated_holes_conserve_area_without_covering_openings():
    pieces = partition_floor(FLOOR, HOLES)
    assert sum(polygon_area(p) for p in pieces) == pytest.approx(94.)
    rng = np.random.default_rng(147)
    for point in rng.uniform(-4.99, 4.99, (1000, 2)):
        count = sum(contains(piece, point) for piece in pieces)
        assert count == (0 if any(contains(h['polygon_xy'], point) for h in HOLES) else 1)


@pytest.mark.parametrize("polygon", [
    [[-6., -1.], [0., -1.], [0., 1.], [-6., 1.]],
    [[0., 0.], [0., 1.], [1., 1.], [1., 0.]],
    [[0., 0.], [1., 0.], [.5, .2], [1., 1.], [0., 1.]],
    [[0., 0.], [1., 0.], [float('nan'), 1.]],
])
def test_bad_aperture_is_rejected(polygon):
    with pytest.raises(ValueError):
        partition_floor(FLOOR, [{"polygon_xy": polygon}])


def test_overlapping_recesses_require_joint_design():
    with pytest.raises(ValueError, match="overlapping"):
        partition_floor(FLOOR, [HOLES[0], HOLES[0]])


def test_sdk_floor_keeps_material_and_contacts_with_actual_open_collision(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.is_file():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = tmp_path / "verify.py"
    script.write_text('''
import json,sys
from pathlib import Path
import numpy as np
from pxr import Sdf,Usd,UsdGeom,UsdPhysics,UsdShade
from fede.eal.scenes.floor_apertures import apply_floor_apertures, validate_floor_apertures
s=Usd.Stage.Open('assets/real2sim/logistics_sorting_benchmark/logistics_sorting_isaac/scene.usda')
s.SetEditTarget(s.GetSessionLayer())
hole={'station':'feed_trough','polygon_xy':[[-2.,-1.],[0.,-1.],[0.,1.],[-2.,1.]],'bottom_z_m':-.22}
result=apply_floor_apertures(s,[hole])
assert result['remaining_ground_area_m2']==96.
assert not s.GetPrimAtPath('/World/Fixtures/floor/FloorCollision').IsActive()
assert not s.GetPrimAtPath('/World/Fixtures/floor/FloorVisual').IsActive()
assert s.GetPrimAtPath('/World/Fixtures/floor').IsA(UsdGeom.Xform)
top_area=0.
for path in result['mesh_paths']:
 p=s.GetPrimAtPath(path);m=UsdGeom.Mesh(p)
 assert UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
 assert UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()=='convexHull'
 assert abs(p.GetAttribute('physxCollision:contactOffset').Get()-.002)<1e-8
 assert p.GetAttribute('physxCollision:restOffset').Get()==0.
 assert str(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath())=='/World/Looks/Concrete'
 physical=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial('physics')[0]
 assert str(physical.GetPath())=='/World/Looks/StaticPhysics'
 assert abs(physical.GetPrim().GetAttribute('physics:staticFriction').Get()-1.2)<1e-6
 assert abs(physical.GetPrim().GetAttribute('physics:dynamicFriction').Get()-1.2)<1e-6
 assert abs(physical.GetPrim().GetAttribute('physics:restitution').Get()-.01)<1e-6
 points=np.asarray(m.GetPointsAttr().Get());indices=list(m.GetFaceVertexIndicesAttr().Get());offset=0
 for count in m.GetFaceVertexCountsAttr().Get():
  face=points[indices[offset:offset+count]];offset+=count
  if count==3 and np.all(abs(face[:,2])<1e-8):
   top_area+=np.linalg.norm(np.cross(face[1]-face[0],face[2]-face[0]))/2
   center=face.mean(axis=0)
   assert not (-2.<center[0]<0. and -1.<center[1]<1.)
 uv=np.asarray(UsdGeom.PrimvarsAPI(m).GetPrimvar('st').Get())
 assert np.isfinite(uv).all()
 assert len(uv)==len(indices)
assert abs(top_area-96.)<1e-6
base=UsdGeom.Mesh(s.GetPrimAtPath('/World/Fixtures/floor/CutFloor/Pit00Base'))
assert abs(np.asarray(base.GetPointsAttr().Get())[:,2].max()+.22)<1e-7
assert len([p for p in result['mesh_paths'] if 'Wall' in p])==4
assert validate_floor_apertures(s,result)['status']=='passed',validate_floor_apertures(s,result)
old=s.GetPrimAtPath('/World/Fixtures/floor/FloorCollision')
old.SetActive(True)
assert any('original_floor' in x for x in validate_floor_apertures(s,result)['errors'])
old.SetActive(False)
wall=s.GetPrimAtPath('/World/Fixtures/floor/CutFloor/Pit00Wall00')
UsdPhysics.CollisionAPI(wall).GetCollisionEnabledAttr().Set(False)
assert any('collision_missing' in x for x in validate_floor_apertures(s,result)['errors'])
UsdPhysics.CollisionAPI(wall).GetCollisionEnabledAttr().Set(True)
from pxr import Gf
move=UsdGeom.Xformable(wall).AddTranslateOp()
move.Set(Gf.Vec3d(10,0,0))
assert any('pit_lining_geometry_changed' in x for x in validate_floor_apertures(s,result)['errors'])
move.Set(Gf.Vec3d(0,0,0))
bindings=UsdShade.MaterialBindingAPI(wall)
bindings.Bind(UsdShade.Material.Get(s,'/World/Looks/Concrete'),materialPurpose='physics')
assert any('physics_material_changed' in x for x in validate_floor_apertures(s,result)['errors'])
bindings.Bind(UsdShade.Material.Get(s,'/World/Looks/StaticPhysics'),materialPurpose='physics')
before=list(base.GetPointsAttr().Get())
base.GetPointsAttr().Set([(v[0],v[1],v[2]-.1) for v in before])
assert any('pit_base' in x for x in validate_floor_apertures(s,result)['errors'])
base.GetPointsAttr().Set(before)
assert validate_floor_apertures(s,result)['status']=='passed'
second=Usd.Stage.Open(s.GetRootLayer(),Sdf.Layer.CreateAnonymous())
second.SetEditTarget(second.GetSessionLayer())
fractional={'station':'feed_trough','polygon_xy':[[-2.12345679,-1.09876543],[.14738291,-1.09876543],[.14738291,1.23659143],[-2.12345679,1.23659143]],'bottom_z_m':-.231437}
rounded=apply_floor_apertures(second,[fractional])
assert rounded['apertures'][0]['requested_polygon_xy']==fractional['polygon_xy']
assert rounded['apertures'][0]['polygon_xy']!=fractional['polygon_xy']
assert validate_floor_apertures(second,rounded)['status']=='passed',validate_floor_apertures(second,rounded)
try:apply_floor_apertures(s,[hole])
except ValueError:pass
else:raise AssertionError('duplicate floor mutation accepted')
Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
s.GetSessionLayer().Export(str(Path(sys.argv[1]).with_suffix('.usda')))
print('96 m2 real collision floor, open pit, original material/UV and contact offsets verified')
''')
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([str(sdk), str(script), str(tmp_path / "floor_report.json")], cwd=root,
                            env=dict(os.environ, PYTHONPATH=str(root / "src"), CUDA_VISIBLE_DEVICES="",
                                     PXR_WORK_THREAD_LIMIT="4"), capture_output=True, text=True, timeout=60)
    (tmp_path / "sdk_check.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("hash_seed", [1, 2, 17, 123])
def test_historical_floor_precision_is_exact_across_process_hash_seeds(tmp_path, hash_seed):
    """Compare real geometry with immutable audit bytes, including negatives."""
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    root = Path(__file__).resolve().parents[2]
    legacy = root / "runs/eal_completion_20261024_02/scenes/sorting_23017"
    if not sdk.is_file() or not legacy.is_dir():
        pytest.skip("installed USD SDK and sealed historical height scene unavailable")
    script = tmp_path / "historical_floor.py"
    script.write_text('''
import json, sys
from pathlib import Path
from pxr import Usd, UsdPhysics
from fede.eal.scenes.floor_apertures import validate_floor_apertures
from fede.eal.scenes.sorting_heights import validate_heights
legacy=Path(sys.argv[1])
spec=json.loads((legacy/'scene_spec.json').read_text())
report=json.loads((legacy/'height_reassembly.json').read_text())
sealed=json.loads((legacy/'fidelity/audit.json').read_text())['functional_heights']
stage=Usd.Stage.Open(str(legacy/'scene.usda'))
baseline=Usd.Stage.Open(str(legacy/'source_baseline.usda'))
stage.SetEditTarget(stage.GetSessionLayer())
actual=validate_heights(stage, baseline, spec, report)
assert actual==sealed, {'actual':actual['floor_apertures'],'sealed':sealed['floor_apertures']}
assert actual['floor_apertures']['status']=='passed'
floor=report['floor']
original=stage.GetPrimAtPath(floor['source_floor_path']+'/FloorCollision')
original.SetActive(True)
assert any('original_floor_not_preserved_inactive' in error for error in validate_floor_apertures(stage,floor)['errors'])
original.SetActive(False)
slab=stage.GetPrimAtPath(next(path for path in floor['mesh_paths'] if '/Slab' in path))
UsdPhysics.CollisionAPI(slab).GetCollisionEnabledAttr().Set(False)
assert any('floor_construction_collision_missing' in error for error in validate_floor_apertures(stage,floor)['errors'])
UsdPhysics.CollisionAPI(slab).GetCollisionEnabledAttr().Set(True)
assert validate_heights(stage,baseline,spec,report)==sealed
print(json.dumps(actual['floor_apertures'],sort_keys=True,separators=(',',':')))
''')
    result = subprocess.run([str(sdk), str(script), str(legacy)], cwd=root,
        env=dict(os.environ, PYTHONPATH=str(root / "src"), CUDA_VISIBLE_DEVICES="",
                 PXR_WORK_THREAD_LIMIT="4", PYTHONHASHSEED=str(hash_seed)),
        capture_output=True, text=True, timeout=90, check=False)
    (tmp_path / "sdk_check.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
