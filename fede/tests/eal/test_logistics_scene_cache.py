"""USD-only cache regressions; no simulator or physical acceptance claims."""
from types import SimpleNamespace
import numpy as np
import pytest


def test_pose_readback_stays_fresh_and_real_shape_edits_invalidate_cached_hull():
    pytest.importorskip('pxr')
    from pxr import Usd,UsdGeom,UsdPhysics
    from fede.eal.logistics_planning_scene import scene_geometry
    from fede.eal.source_collision_geometry import place_record
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    cube=UsdGeom.Cube.Define(stage,'/World/Box');cube.CreateSizeAttr(1.)
    collider=UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    translate=cube.AddTranslateOp();translate.Set((0.,0.,0.))
    owner=SimpleNamespace();roots={'box':'/World/Box'}
    first=scene_geometry(owner,stage,roots)
    translate.Set((2.,0.,0.))
    cached=scene_geometry(owner,stage,roots)
    assert cached is first
    actual=np.eye(4);actual[0,3]=2.
    placed=place_record(cached['records'][0],{'/World/Box':actual})
    np.testing.assert_allclose(placed['vertices'].min(0),[1.5,-.5,-.5])
    cube.GetSizeAttr().Set(2.)
    edited=scene_geometry(owner,stage,roots)
    assert edited is not cached
    assert np.max(np.abs(edited['records'][0]['vertices']))==1.
    collider.GetCollisionEnabledAttr().Set(False)
    assert scene_geometry(owner,stage,roots)['records']==[]


def test_capture_attaches_actual_contained_goods_and_keeps_spilled_goods_in_world():
    pytest.importorskip('pxr')
    from pxr import Usd,UsdGeom,UsdPhysics
    from fede.eal.logistics_planning_scene import capture
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    roots={'tote':'/World/Tote','inside':'/World/Inside','spilled':'/World/Spilled'}
    states={}
    for identity,path in roots.items():
        cube=UsdGeom.Cube.Define(stage,path);cube.CreateSizeAttr(.4 if identity=='tote' else .05)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim());UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        states[identity]={'position':[1.,0.,0.] if identity=='spilled' else [0.,0.,0.],
            'quaternion_xyzw':[0.,0.,0.,1.],'held_by':['left_gripper'] if identity=='tote' else []}
    manifest={'objects':{key:{'prim_path':path} for key,path in roots.items()}}
    full={'bins':[{'id':'tote','expected_product_ids':['inside','spilled']}],
        'product_geometry':{key:{'half_extents':[.025]*3} for key in ('inside','spilled')},
        'bin_geometry':{'tote':{'interior_half_extents':[.15]*3}}}
    owner=SimpleNamespace(_knowledge={'native_manifest':full,'task':{'thresholds':{'containment_tolerance_m':.001}}})
    native=SimpleNamespace(stage=stage,manifest=manifest,evaluation_state=lambda:{'objects':states})
    skills=SimpleNamespace(native=native,owner=owner,_base=lambda:np.eye(4),
        _end_pose=lambda arm:np.eye(4),_measured_joints=lambda:{'left_joint':0.})
    result=capture(skills)
    assert {item['object_id'] for item in result['attachments']}=={'tote','inside'}
    assert [item['name'] for item in result['scene']]==['/World/Spilled']
    goods=next(item for item in result['attachments'] if item['object_id']=='inside')
    assert goods['contained_by']=='tote' and goods['grasp_verified'] is False
    assert goods['spheres'] and result['information_channel']=='world_fact'


def test_collision_notice_lookup_preserves_path_boundaries_and_overlap_semantics():
    from fede.eal.logistics_planning_scene import _collider_ancestors, _touches_collider
    colliders = {f'/World/Fixtures/Body{i}/Shape' for i in range(170)}
    colliders |= {'/World/Direct', '/World/Robot/Hand/Collision'}
    ancestors = _collider_ancestors(colliders)
    candidates = {'/', '/World', '/World/Fixtures', '/World/Unrelated',
                  '/World/Robot', '/World/Robot/Hand', '/World/Directly',
                  '/World/Fixtures/Body170/Shape'}
    for shape in colliders:
        candidates.update({shape, shape+'/Child', shape+'/Child/Grandchild',
                           shape+'Sibling', shape.rpartition('/')[0]})
    for prim in candidates:
        original = any(prim == shape or shape.startswith(prim+'/') or prim.startswith(shape+'/')
                       for shape in colliders)
        assert _touches_collider(prim, colliders, ancestors) == original, prim


def test_collision_notice_lookup_does_not_scan_the_collider_collection():
    from fede.eal.logistics_planning_scene import _collider_ancestors, _touches_collider
    paths = {f'/World/Fixtures/Body{i}/Shape' for i in range(10000)}
    ancestors = _collider_ancestors(paths)
    class MembershipOnly(set):
        lookups = 0
        def __iter__(self):
            raise AssertionError('one notice must not iterate all colliders')
        def __contains__(self, value):
            self.lookups += 1
            return super().__contains__(value)
    colliders = MembershipOnly(paths)
    prim = '/World/Robot/Unrelated/Joint/State'
    assert not _touches_collider(prim, colliders, ancestors)
    assert colliders.lookups <= prim.count('/')
    assert _touches_collider('/World/Fixtures/Body12/Shape/Child', colliders, ancestors)


def test_cached_collision_notices_keep_rigid_pose_exemption_and_conservative_shape_invalidation():
    pytest.importorskip('pxr')
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    from fede.eal.logistics_planning_scene import scene_geometry
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    parent = UsdGeom.Xform.Define(stage, '/World/Fixtures')
    parent_move = parent.AddTranslateOp(); parent_move.Set((0.,0.,0.))
    body = UsdGeom.Xform.Define(stage, '/World/Fixtures/Body')
    body_move = body.AddTranslateOp(); body_move.Set((0.,0.,0.))
    body_scale = body.AddScaleOp(); body_scale.Set((1.,1.,1.))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    cube = UsdGeom.Cube.Define(stage, '/World/Fixtures/Body/Shape')
    cube.CreateSizeAttr(1.)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    child = UsdGeom.Xform.Define(stage, '/World/Fixtures/Body/Shape/Child')
    child_attr = child.GetPrim().CreateAttribute('test:value', Sdf.ValueTypeNames.Double)
    child_attr.Set(0.)
    unrelated = UsdGeom.Xform.Define(stage, '/World/Unrelated')
    unrelated_attr = unrelated.GetPrim().CreateAttribute('test:value', Sdf.ValueTypeNames.Double)
    unrelated_attr.Set(0.)
    owner = SimpleNamespace(); roots = {'box':'/World/Fixtures/Body'}
    first = scene_geometry(owner, stage, roots)
    revision = owner._planning_source_geometry['revision']
    unrelated_attr.Set(1.)
    body_move.Set((1.,0.,0.))
    assert scene_geometry(owner, stage, roots) is first
    assert owner._planning_source_geometry['revision'] == revision
    for edit in (lambda:parent_move.Set((1.,0.,0.)),
                 lambda:child_attr.Set(1.), lambda:body_scale.Set((2.,1.,1.)),
                 lambda:UsdGeom.Xform.Define(stage, '/World/NewUnrelatedResync')):
        previous = scene_geometry(owner, stage, roots)
        edit()
        assert scene_geometry(owner, stage, roots) is not previous
