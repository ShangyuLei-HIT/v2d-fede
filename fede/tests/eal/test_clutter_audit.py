"""Independent USD negative cases for preservation of multi-part clutter."""

import os
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.eal.scenes.catalog import ROOT


def test_natural_sku_reservation_uses_its_rotated_world_dimensions():
    from fede.eal.scenes.clutter import _reservations

    table = {
        "id": "DispatchTable",
        "prim_path": "/World/Fixtures/DispatchTable",
        "position_xyz": [3, 4, 1],
        "dimensions_xyz": [4, 2, 2],
        "yaw_degrees": 90,
    }
    spec = {
        "task": {"id": "tote_exchange"},
        "task_binding": {
            "source": {"stage_sha256": "frozen"},
            "disabled_prims": [],
            "fixture_sku": {"family_id": "packing_c02"},
            "native_manifest": {"fixtures": [table], "robot": {"position_xyz": [0, 0, 0]}},
            "station_paths": {table["prim_path"]: "destination"},
            "station_transforms": {"destination": {"must_not_be_used_twice": True}},
        },
    }
    catalog = {
        "reservations": {
            "tote_exchange": {
                "source_stage_sha256": "frozen",
                "floor_bounds_xy": [[-10, -10], [10, 10]],
                "bounds": [
                    {"prim_path": table["prim_path"], "bounds": [[-0.5, -0.5, 0], [0.5, 0.5, 1]]}
                ],
            }
        }
    }
    boxes, _ = _reservations(spec, catalog)
    assert boxes[0][0] == pytest.approx([2, 2])
    assert boxes[0][1] == pytest.approx([4, 6])


def test_no_room_for_clutter_fails_with_a_finite_sampling_budget(monkeypatch):
    from fede.eal.scenes import clutter

    class Counted(random.Random):
        calls = 0

        def uniform(self, a, b):
            self.calls += 1
            assert self.calls <= 4 * 192 * 3
            return super().uniform(a, b)

    rng = Counted(1)
    monkeypatch.setattr(
        clutter, "_reservations", lambda *_: ([[[-5, -5], [5, 5]]], [[-5, -5], [5, 5]])
    )
    spec = {"split": "dev", "constraints": {"profile": "clean"}}
    with pytest.raises(ValueError, match="three categories in finite budget"):
        clutter.sample_clutter(spec, SimpleNamespace(rng=lambda _: rng))
    assert rng.calls > 0


def test_clutter_auditor_rejects_part_transform_normals_and_physics_changes(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.exists():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = r"""
import itertools,json,sys
from pathlib import Path
from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,UsdShade
from fede.eal.scenes.clutter import validate_clutter,_footprint
from fede.eal.scenes.geometry import yaw_quaternion
root=Path(sys.argv[1]);(root/'assets/warehouse').mkdir(parents=True)
for name in ('source.mdl','albedo.png','replacement.png'):
    (root/'assets/warehouse'/name).write_bytes(b'fixture identity for asset-path tests')
stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1)
UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.Xform.Define(stage,'/World')
material=UsdShade.Material.Define(stage,'/World/Contact')
physical=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
physical.CreateStaticFrictionAttr(.8);physical.CreateDynamicFrictionAttr(.6)
physical.CreateRestitutionAttr(0.)
spec={'task_binding':{'clutter':{'assets':[]}},'entities':[]}
for index,category in enumerate(('chair','cart','table')):
    relative=f'{category}.usda';path=root/'assets/warehouse'/relative
    raw=Usd.Stage.CreateNew(str(path));asset=UsdGeom.Xform.Define(raw,'/Asset')
    raw.SetDefaultPrim(asset.GetPrim())
    UsdGeom.SetStageMetersPerUnit(raw,1);UsdGeom.SetStageUpAxis(raw,'Z')
    look=UsdShade.Material.Define(raw,'/Asset/Looks/Original')
    shader=UsdShade.Shader.Define(raw,'/Asset/Looks/Original/Shader')
    shader.SetSourceAsset(Sdf.AssetPath('source.mdl'),'mdl')
    shader.SetSourceAssetSubIdentifier('fixture_material','mdl')
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.35)
    shader.CreateInput('texture',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('albedo.png'))
    look.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    for name,radius in [('Outer',1.),('Inner',.2)]:
        mesh=UsdGeom.Mesh.Define(raw,'/Asset/'+name)
        mesh.CreatePointsAttr([(x,y,1+z) for x,y,z in itertools.product((-radius,radius),repeat=3)])
        mesh.CreateFaceVertexCountsAttr([4]*6)
        mesh.CreateFaceVertexIndicesAttr([0,1,3,2,4,6,7,5,0,4,5,1,2,3,7,6,0,2,6,4,1,5,7,3])
        mesh.CreateNormalsAttr([(0,0,1)]*8);mesh.SetNormalsInterpolation('vertex')
        mesh.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    raw.GetRootLayer().Save()
    item_path='/World/Clutter/'+category;position=[4.*index,0.,0.];yaw=.3
    model=UsdGeom.Xform.Define(stage,item_path)
    model.AddTranslateOp().Set(Gf.Vec3d(*position));model.AddRotateZOp().Set(yaw*180/3.141592653589793)
    nested=UsdGeom.Xform.Define(stage,item_path+'/Units/Origin/Model')
    nested.GetPrim().GetReferences().AddReference(str(path))
    for prim in Usd.PrimRange(nested.GetPrim()):
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
    spec['task_binding']['clutter']['assets'].append({'asset_id':category,'category':category,'relative_path':relative,
        'dimensions_m':[2,2,2],'native_bounds':[[-1,-1,0],[1,1,2]],'meters_per_unit':1.})
    spec['entities'].append({'entity_id':category,'asset_id':category,'prim_path':item_path,
        'position':position,'orientation':yaw_quaternion(yaw),'geometry':{'simready_clutter':True,
        'category':category,'bounds_xy':_footprint(position,[2,2,2],yaw)}})
baseline=validate_clutter(stage,spec,root)
assert baseline['status']=='passed',baseline
stage.SetEditTarget(stage.GetSessionLayer())
target=stage.GetPrimAtPath('/World/Clutter/chair/Units/Origin/Model/Inner')
def rejected(prefix):
    result=validate_clutter(stage,spec,root)
    assert result['status']=='failed' and any(e.startswith(prefix) for e in result['errors']),result
    stage.GetSessionLayer().Clear()
# Inner-part motion leaves the aggregate bounds exactly unchanged.
UsdGeom.Xformable(target).AddTranslateOp().Set(Gf.Vec3d(.1,0,0))
rejected('clutter_part_transform_changed:')
UsdGeom.Mesh(target).GetNormalsAttr().Set([(0,0,-1)]*8)
rejected('clutter_mesh_changed:')
UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath('/World/Clutter/chair')).CreateRigidBodyEnabledAttr(True)
rejected('clutter_is_not_static:')
physical.CreateStaticFrictionAttr(0.)
rejected('clutter_contact_material_changed:')
magenta=UsdShade.Material.Define(stage,'/World/Magenta')
shader=UsdShade.Shader.Define(stage,'/World/Magenta/Shader');shader.CreateIdAttr('UsdPreviewSurface')
shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1,0,1))
magenta.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/Clutter/chair')).Bind(magenta,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
rejected('clutter_source_material_binding_changed:')
original=UsdShade.Shader(stage.GetPrimAtPath('/World/Clutter/chair/Units/Origin/Model/Looks/Original/Shader'))
original.GetInput('roughness').Set(.99)
rejected('clutter_source_shader_value_changed:')
original.GetInput('texture').Set(Sdf.AssetPath(str(root/'assets/warehouse/replacement.png')))
rejected('clutter_source_shader_value_changed:')
spec['entities'][0]['geometry']['category']='fictional_fourth_category'
rejected('clutter_category_differs_from_physical_asset:')
print(json.dumps({'baseline_passed':True,'independent_negative_cases':8}))
"""
    result = subprocess.run(
        [str(sdk), "-P", "-c", script, str(tmp_path)],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), PXR_WORK_THREAD_LIMIT="4"),
        text=True,
        capture_output=True,
        check=False,
    )
    (tmp_path / "audit.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
