"""Verify actual-pose placement and frozen geometry provenance gates."""
import copy
from pathlib import Path

import numpy as np
import pytest

from fede.eal.g1_navigation import SourceEnvelope,base_matrix
from fede.eal.source_collision_geometry import convex_hull,UnknownCollisionGeometry
from test_g1_navigation import actor,box


ROOT=Path('/synthetic/verified/package')
ROBOT='/World/Robot/pelvis/shape'


def record(path,center,*,identity=None,body=None,ground=False):
    points,_=box(np.zeros(3) if body else np.asarray(center),np.full(3,.1))
    pose=np.eye(4);pose[:3,3]=center
    return {'path':path,'role':'robot' if path==ROBOT else 'environment',
        'structural_role':'ground' if ground else None,'representation':'convexHull','vertices':points,
        'triangles':None,'rigid_body_path':body,'rigid_body_name':'pelvis' if path==ROBOT else 'other',
        'canonical_entity_id':identity,'vertex_frame':'rigid_body_local' if body else 'world',
        'authored_body_world_matrix':pose if body else None,'requires_native_body_pose':body is not None}


def construct(monkeypatch,*,ground_status='verified_frozen_compiler',machine=False):
    from fede.eal import source_collision_geometry as geometry,g1_navigation
    rows=[record(ROBOT,[0,0,0],body='/World/Robot/pelvis'),
        record('/World/Ground',[0,0,-1.],ground=True),
        record('/World/Other/shape',[2,0,.7],identity='other',body='/World/Other')]
    if machine:rows.append(record('/World/Machine/deck',[4,0,0],body='/World/Machine/deck'))
    source={'stage_path':str(ROOT/'scene.usda'),'records':rows,'ground_classification_status':ground_status}
    monkeypatch.setattr(geometry,'read_compiled_geometry',lambda *a,**kw:source)
    profile={'native_robot_manifest':{'collision_prims':{'pelvis':[ROBOT]}},
             'end_effectors':{'left':{'contact_paths':[]},'right':{'contact_paths':[]}}}
    monkeypatch.setattr(g1_navigation,'native_profile',lambda name:profile)
    locator={'path':str(ROOT/'scene.usda'),'sha256':'sha256:synthetic','package_root':str(ROOT),
             'access':'read_only_authored_geometry'}
    nav={'bounds_xy':[[-5,-5],[5,5]],'obstacles':[{'id':'static-kept','center_xyz':[-4,4,1],
        'dimensions_xyz':[.1,.1,1],'yaw_degrees':0}]}
    e=SourceEnvelope(nav,locator)
    points,planes=box(np.zeros(3),np.full(3,.1))
    e.measured_parts=lambda a,base=None:[(ROBOT,points,planes,base_matrix(a) if base is None else base)]
    return e


def delivered(position=(2,0,.7)):
    return {'robot_observable':actor(),'world_fact':{'contact_pairs':[],
        'tote_exchange':{'bins':{'other':{'position':list(position),'quaternion_xyzw':[0,0,0,1]}}}},
        'scene':{'manifest':{'bins':[],'elevation_stations':{}}},'task':{}}


def test_legacy_package_ground_omission_cannot_be_relabelled_from_runtime_names(monkeypatch):
    with pytest.raises(ValueError,match='unknown_legacy_package'):
        construct(monkeypatch,ground_status='unknown_legacy_package_without_ground_collision')


def test_other_dynamic_cargo_uses_current_native_pose_and_stays_in_global_map(monkeypatch):
    e=construct(monkeypatch);sample=delivered()
    e.bind(sample)
    assert e.clear(sample['robot_observable'])[0]
    assert [row['id'] for row in e.navigation['obstacles']]==['static-kept','native_dynamic:other']
    sample=delivered((0,0,.7));e.bind(sample)
    clear,collision=e.clear(sample['robot_observable'])
    assert not clear and collision['environment_collider']=='/World/Other/shape'
    assert e.public_navigation['obstacles'][0]['id']=='static-kept'


def test_missing_actual_dynamic_pose_never_falls_back_to_authored_pose(monkeypatch):
    e=construct(monkeypatch);sample=delivered();sample['world_fact']['tote_exchange']['bins']={}
    with pytest.raises(UnknownCollisionGeometry,match='missing native body-root pose'):e.bind(sample)


def test_machine_requires_full_actual_tensor_pose_not_guide_reference_or_authored_default(monkeypatch):
    e=construct(monkeypatch,machine=True);sample=delivered()
    with pytest.raises(UnknownCollisionGeometry,match='Machine/deck'):e.bind(sample)
    sample['world_fact']['elevation_stations']={'shelf_lift':{'native_body_poses':{
        '/World/Machine/deck':{'position':[4,0,0],'quaternion_xyzw':[0,0,0,1],
            'native_dtype':'float32','source':'author_pose'}}}}
    with pytest.raises(ValueError,match='actual_native_tensor'):e.bind(sample)
    sample['world_fact']['elevation_stations']['shelf_lift']['native_body_poses']['/World/Machine/deck']['source']='active_PhysX_articulation_link_transform_tensors'
    e.bind(sample)
    assert e.clear(sample['robot_observable'])[0]


def test_an_empty_hand_contact_cannot_authorize_ignoring_a_static_table(monkeypatch):
    e=construct(monkeypatch)
    e.gripper_paths={ROBOT};e.support_paths=set();e.held_identity=None
    e.contacts=[(ROBOT,'/World/StaticTable')]
    assert e._intentional_contact(ROBOT,{'path':'/World/StaticTable','canonical_entity_id':None}) is False
