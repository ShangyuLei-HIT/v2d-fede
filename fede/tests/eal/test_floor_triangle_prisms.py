"""A static triangle collision mesh must prove the original closed floor solid."""
from copy import deepcopy
from pathlib import Path
import os
import subprocess

import numpy as np
import pytest

from fede.eal.scenes.floor_apertures import validate_closed_extrusion_prism


SQUARE=[[-2.,-1.],[2.,-1.],[2.,1.],[-2.,1.]]
PENTAGON=[[-3.,-2.],[2.,-2.],[3.,0.],[1.,2.],[-3.,1.]]


def cube():
    points=[[x,y,z] for z in (-.05,0.) for x,y in SQUARE]
    return points,[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]


def pentagonal_prism():
    # Two cap diagonals, including a different valid triangulation than _prism.
    points=[[x,y,z] for z in (-.05,0.) for x,y in PENTAGON]
    faces=[[0,2,1],[0,4,2],[2,4,3],[5,6,7],[5,7,9],[7,8,9],
        [0,1,6,5],[1,2,7,6],[2,3,8,7],[3,4,9,8],[4,0,5,9]]
    return points,faces


def validate(points,faces,polygon=SQUARE):
    return validate_closed_extrusion_prism(points,[len(face) for face in faces],
        [i for face in faces for i in face],polygon_xy=polygon,bottom=-.05,top=0.)


@pytest.mark.parametrize('shape',['six_quad_cube','n_gon_cut_floor','triangulated_sides'])
def test_same_closed_source_prism_accepts_complete_oriented_mesh(shape):
    points,faces=cube() if shape!='n_gon_cut_floor' else pentagonal_prism()
    if shape=='triangulated_sides':
        faces=faces[:2]+[triangle for a,b,c,d in faces[2:] for triangle in ([a,b,c],[a,c,d])]
    assert validate(points,faces,PENTAGON if shape=='n_gon_cut_floor' else SQUARE)==[]


@pytest.mark.parametrize('damage',['missing_bottom','missing_top','wrong_side','side_winding',
    'cap_winding','overlap','extra_vertex','wrong_z','partial_cap','invalid_index','unused_vertex'])
def test_bounds_or_area_cannot_hide_missing_inverted_or_extra_surfaces(damage):
    points,faces=deepcopy(cube())
    if damage=='missing_bottom':faces.pop(0)
    elif damage=='missing_top':faces.pop(1)
    elif damage=='wrong_side':faces[2]=[0,2,6,4]
    elif damage=='side_winding':faces[2].reverse()
    elif damage=='cap_winding':faces[1].reverse()
    elif damage=='overlap':faces.append(list(faces[1]))
    elif damage=='extra_vertex':points.append([0.,0.,0.])
    elif damage=='wrong_z':points[6][2]+=.01
    elif damage=='partial_cap':faces[1]=[4,5,6]
    elif damage=='invalid_index':faces[0][0]=42
    else:faces=[[4 if i==0 else i for i in face] for face in faces]
    assert validate(points,faces),damage


def test_source_vertex_reordering_preserves_geometry_but_does_not_merge_any_vertex():
    points,faces=pentagonal_prism()
    permutation=[7,0,9,3,1,6,4,8,2,5]
    remap={old:new for new,old in enumerate(permutation)}
    assert validate([points[i] for i in permutation],[[remap[i] for i in face] for face in faces],PENTAGON)==[]


def test_actual_usd_rotated_cut_floor_none_checks_full_solid_and_static_ancestry(tmp_path):
    sdk=Path(os.environ.get('HOMEBODY_ISAAC_PYTHON','/isaac-sim/python.sh'))
    if not sdk.is_file():pytest.skip('installed OpenUSD SDK unavailable')
    script=tmp_path/'verify_triangle_floor.py'
    script.write_text('''
import json,sys
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from fede.eal.scenes.floor_apertures import apply_floor_apertures,validate_floor_apertures
stage=Usd.Stage.Open('assets/real2sim/logistics_sorting_benchmark/logistics_sorting_isaac/scene.usda')
stage.SetEditTarget(stage.GetSessionLayer())
hole={'station':'feed_trough','polygon_xy':[[1.,-4.],[3.,-2.],[2.,-1.],[0.,-3.]],'bottom_z_m':-.22}
report=apply_floor_apertures(stage,[hole])
assert any(len(p)>4 for p in report['ground_polygons_xy']),report['ground_polygons_xy']
legacy=validate_floor_apertures(stage,report)
assert legacy['status']=='passed',legacy
for path in report['mesh_paths']:
    UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath(path)).GetApproximationAttr().Set('none')
assert validate_floor_apertures(stage,report)==legacy,validate_floor_apertures(stage,report)
target=stage.GetPrimAtPath(next(p for p in report['mesh_paths'] if '/Slab' in p))
mesh=UsdGeom.Mesh(target)
counts=list(mesh.GetFaceVertexCountsAttr().Get());indices=list(mesh.GetFaceVertexIndicesAttr().Get())
points=list(mesh.GetPointsAttr().Get())
faces=[];offset=0
for count in counts:
    faces.append(indices[offset:offset+count]);offset+=count
def set_faces(value):
    mesh.GetFaceVertexCountsAttr().Set([len(face) for face in value])
    mesh.GetFaceVertexIndicesAttr().Set([i for face in value for i in face])
def reject(label):
    measured=validate_floor_apertures(stage,report)
    assert measured['status']=='failed' and any('floor_triangle_mesh_' in e for e in measured['errors']),(label,measured)
for label,changed in [('missing_cap',faces[1:]),('wrong_side',faces[:-1]+[[0,2,3]]),
    ('cap_winding',[list(reversed(faces[0]))]+faces[1:]),('overlap',faces+[faces[0]])]:
    set_faces(changed);reject(label);set_faces(faces)
mesh.GetHoleIndicesAttr().Set([0]);reject('added_hole');mesh.GetHoleIndicesAttr().Set([])
mesh.GetPointsAttr().Set(points+[Gf.Vec3f(0.,0.,0.)]);reject('extra_vertex');mesh.GetPointsAttr().Set(points)
changed=list(points);changed[0]=Gf.Vec3f(points[0][0],points[0][1],points[0][2]-.01)
mesh.GetPointsAttr().Set(changed);reject('wrong_z');mesh.GetPointsAttr().Set(points)
body=UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(report['source_floor_path']))
body.CreateRigidBodyEnabledAttr(True);reject('dynamic_floor_ancestor');body.GetRigidBodyEnabledAttr().Set(False)
mesh.GetOrientationAttr().Set('leftHanded');reject('left_handed');mesh.GetOrientationAttr().Set('rightHanded')
assert validate_floor_apertures(stage,report)==legacy,validate_floor_apertures(stage,report)
Path(sys.argv[1]).write_text(json.dumps({'legacy':legacy,'triangle_mesh':validate_floor_apertures(stage,report)},indent=2))
print('rotated n-gon closed-prism triangle floor and independent negative gates passed')
''')
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([str(sdk),str(script),str(tmp_path/'triangle_floor_report.json')],cwd=root,
        env=dict(os.environ,PYTHONPATH=str(root/'src'),CUDA_VISIBLE_DEVICES='',PXR_WORK_THREAD_LIMIT='4'),
        capture_output=True,text=True,timeout=90,check=False)
    (tmp_path/'usd_check.log').write_text(result.stdout+result.stderr)
    assert result.returncode==0,result.stdout+result.stderr
