"""Convex/real-triangle contracts do not establish native qualification."""
import copy,itertools
import numpy as np
import pytest
from fede.eal.source_collision_geometry import (UnknownCollisionGeometry,convex_hull,convex_intersection,convex_mesh_intersections,place_record,world_body_poses,intersect_record)

def cube(center=(0,0,0),half=1.):
 return np.asarray(list(itertools.product([-half,half],repeat=3)))+center

def test_convex_separation_and_declared_total_clearance_margin():
 a=convex_hull(cube());b=convex_hull(cube([2.001,0,0]))
 assert convex_intersection(a,b) is None
 assert convex_intersection(a,b,margin_m=.002) is not None
 assert convex_intersection(a,convex_hull(cube([2.005,0,0])),margin_m=.002) is None

def test_real_triangle_crossing_is_detected_even_without_a_vertex_inside_robot():
 h=convex_hull(cube());vertices=np.array([[-2.,0,0],[2.,0,0],[0,2.,0]])
 assert convex_mesh_intersections(h,vertices,np.array([[0,1,2]]))


def test_planar_source_is_not_silently_thickened_or_filled():
 h=convex_hull(cube());v=np.array([[1.001,-2,-2],[1.001,2,-2],[1.001,0,2]])
 r={'vertices':v,'triangles':np.array([[0,1,2]]),'vertex_frame':'world','representation':'none'}
 assert intersect_record(h,r)==[]
 assert intersect_record(h,r,margin_m=.002)
 with pytest.raises(UnknownCollisionGeometry,match='planar'):convex_hull(v)


def test_dynamic_body_requires_native_root_pose_and_preserves_scaled_local_geometry():
 r={'path':'/World/Tote/Shape','rigid_body_path':'/World/Tote','canonical_entity_id':'old','vertices':cube(half=.025),'triangles':None,'vertex_frame':'rigid_body_local','representation':'analytic_box','requires_native_body_pose':True,'authored_body_world_matrix':np.eye(4)};original=copy.deepcopy(r)
 with pytest.raises(UnknownCollisionGeometry,match='missing native'):place_record(r,{})
 world={'tote_exchange':{'bins':{'old':{'position':[2,3,4],'quaternion_xyzw':[0,0,0,1]}}}}
 posed=place_record(r,world_body_poses(world,[r]));assert posed['vertices'].min(0)==pytest.approx([1.975,2.975,3.975]);assert np.ptp(posed['vertices'],axis=0)==pytest.approx([.05,.05,.05]);assert r['vertices']==pytest.approx(original['vertices'])
 bad=np.eye(4);bad[0,0]=2
 with pytest.raises(UnknownCollisionGeometry,match='rigid'):place_record(r,{'/World/Tote':bad})


def test_machine_geometry_uses_actual_link_transform_without_authored_pose_fallback():
 r={'rigid_body_path':'/World/Lift/deck','canonical_entity_id':None,'vertices':cube(half=.02),
    'requires_native_body_pose':True,'authored_body_world_matrix':np.eye(4)}
 world={'elevation_stations':{'lift':{'position_m':.8}}}
 with pytest.raises(UnknownCollisionGeometry):place_record(r,world_body_poses(world,[r]))
 world['elevation_stations']['lift']['native_body_poses']={'/World/Lift/deck':
    {'position':[1,2,.81],'quaternion_xyzw':[0,0,0,1],'native_dtype':'float32','source':'native_articulation_link_transform_tensor'}}
 placed=place_record(r,world_body_poses(world,[r]))
 assert placed['vertices'].mean(0)==pytest.approx([1,2,.81])

@pytest.mark.parametrize('margin',[-.001,.051,float('nan'),True])
def test_invalid_planning_margin_cannot_modify_physical_geometry(margin):
 with pytest.raises(ValueError):convex_intersection(convex_hull(cube()),convex_hull(cube()),margin_m=margin)
