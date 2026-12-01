"""Read-only frozen collision geometry and conservative source-space tests.

This module does not control a simulator. USD poses describe initial geometry;
executing dynamic objects require separately recorded native body-root poses.
Robot transforms must come from the measured joints and its native source FK.
"""
from __future__ import annotations

import hashlib
import itertools
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


class UnknownCollisionGeometry(ValueError):
    """Missing geometry/pose information cannot establish clearance."""


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return 'sha256:'+hashlib.file_digest(stream,'sha256').hexdigest()


def _points(value):
    points=np.asarray(value,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise UnknownCollisionGeometry('collision vertices must be finite Nx3')
    return points


def _pose(value):
    if isinstance(value,dict):
        position=np.asarray(value['position'],dtype=float)
        quaternion=np.asarray(value['quaternion_xyzw'],dtype=float)
        if position.shape!=(3,) or quaternion.shape!=(4,) or not np.isfinite(position).all() or not np.isfinite(quaternion).all() or abs(np.linalg.norm(quaternion)-1)>1e-5:
            raise UnknownCollisionGeometry('native body-root pose is malformed')
        result=np.eye(4);result[:3,:3]=Rotation.from_quat(quaternion).as_matrix();result[:3,3]=position
        return result
    result=np.asarray(value,dtype=float)
    if result.shape!=(4,4) or not np.isfinite(result).all() or not np.allclose(result[3],[0,0,0,1],atol=1e-9,rtol=0) or not np.allclose(result[:3,:3].T@result[:3,:3],np.eye(3),atol=1e-6,rtol=0) or abs(np.linalg.det(result[:3,:3])-1)>1e-6:
        raise UnknownCollisionGeometry('body-root matrix must be a finite rigid transform')
    return result


def _entity_id(path,registry):
    matches=[(len(root),identity) for identity,root in registry.items() if path==root or path.startswith(root+'/')]
    return max(matches)[1] if matches else None


def _source_roles(prim):
    """Retain declared roles; do not guess ground from a prim's spelling."""
    metadata={};role=None;ancestor=prim
    while ancestor and not ancestor.IsPseudoRoot():
        for name in ('eal:structural_role','eal:workstation_component','eal:workstation_id','eal:entity_id','eal:barcode'):
            attribute=ancestor.GetAttribute(name);value=attribute.Get() if attribute else None
            if value is not None and name not in metadata:metadata[name]=str(value)
        if role is None and 'eal:structural_role' in metadata:role=metadata['eal:structural_role']
        ancestor=ancestor.GetParent()
    return role,metadata


def read_collision_geometry(stage_path=None,expected_sha256=None,*,entity_roots=None,robot_root='/World/Robot',stage=None):
    """Read every enabled shape, failing closed on unsupported native geometry.

    The caller must verify the composed package dependency closure (the
    ``read_compiled_geometry`` wrapper does this). Raw body prim scales are
    baked into body-local vertices: a native rigid pose does not contain scale.
    ``none`` meshes retain their actual triangle surfaces, including planes.
    """
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    if stage is None:
        path=Path(stage_path).resolve();observed=file_sha256(path)
        if observed!=expected_sha256:raise UnknownCollisionGeometry('frozen stage SHA256 differs')
        stage=Usd.Stage.Open(str(path))
    else:
        if stage_path is not None or expected_sha256 is not None:raise ValueError('live stage reads cannot masquerade as frozen file reads')
        path,observed=None,None
    if not stage:raise UnknownCollisionGeometry('frozen USD stage cannot be opened')
    if UsdGeom.GetStageMetersPerUnit(stage)!=1. or str(UsdGeom.GetStageUpAxis(stage))!='Z':raise UnknownCollisionGeometry('collision source must use metres and Z up')
    registry=dict(entity_roots or {})
    if len(set(registry.values()))!=len(registry):raise UnknownCollisionGeometry('canonical entity roots are not unique')
    cache=UsdGeom.XformCache();rows=[];seen=set()
    for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        if not prim.IsActive() or not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
        name=str(prim.GetPath())
        if name in seen:raise UnknownCollisionGeometry('duplicate physical collider path: '+name)
        seen.add(name);triangles=None;representation='analytic_box';conservatism=None
        if prim.IsA(UsdGeom.Mesh):
            mesh=UsdGeom.Mesh(prim);vertices=_points(mesh.GetPointsAttr().Get());representation=str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or 'none')
            if representation not in {'none','convexHull'}:raise UnknownCollisionGeometry('unsupported mesh cooking approximation '+representation+': '+name)
            faces=mesh.GetFaceVertexCountsAttr().Get();indices=mesh.GetFaceVertexIndicesAttr().Get();triangles=[];cursor=0
            for count in faces:
                if count<3:raise UnknownCollisionGeometry('invalid mesh face: '+name)
                face=indices[cursor:cursor+count];cursor+=count
                for index in range(1,count-1):triangles.append([face[0],face[index],face[index+1]])
            if cursor!=len(indices) or not triangles:raise UnknownCollisionGeometry('incomplete native triangle mesh: '+name)
            triangles=np.asarray(triangles,dtype=np.int32)
            if triangles.min()<0 or triangles.max()>=len(vertices):raise UnknownCollisionGeometry('mesh indices outside source vertices: '+name)
        elif prim.IsA(UsdGeom.Cube):
            half=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
            if not math.isfinite(half) or half<=0:raise UnknownCollisionGeometry('invalid cube dimensions: '+name)
            vertices=np.asarray(list(itertools.product([-half,half],repeat=3)))
        elif prim.IsA(UsdGeom.Cylinder):
            shape=UsdGeom.Cylinder(prim);axis='XYZ'.index(str(shape.GetAxisAttr().Get()));other=[i for i in range(3) if i!=axis];radius=float(shape.GetRadiusAttr().Get());height=float(shape.GetHeightAttr().Get())
            if not np.isfinite([radius,height]).all() or min(radius,height)<=0:raise UnknownCollisionGeometry('invalid cylinder dimensions: '+name)
            outer=radius/math.cos(math.pi/64);vertices=[]
            for end in [-height/2,height/2]:
                for angle in np.arange(64)*2*math.pi/64:
                    point=np.zeros(3);point[axis]=end;point[other]=[outer*math.cos(angle),outer*math.sin(angle)];vertices.append(point)
            vertices=np.asarray(vertices);representation='outer64gon_cylinder';conservatism='circumscribed source cylinder, never a smaller inscribed polygon'
        else:raise UnknownCollisionGeometry('unsupported collision primitive '+str(prim.GetTypeName())+': '+name)
        body=prim
        while body and not body.IsPseudoRoot() and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
        body_path=str(body.GetPath()) if body and not body.IsPseudoRoot() else None;body_pose=np.eye(4);shape_matrix=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        dynamic=False;kinematic=False
        if body_path:
            matrix=cache.GetLocalToWorldTransform(body);quaternion=Gf.Transform(matrix).GetRotation().GetQuat();body_pose[:3,:3]=Rotation.from_quat([*quaternion.GetImaginary(),quaternion.GetReal()]).as_matrix();body_pose[:3,3]=matrix.ExtractTranslation();api=UsdPhysics.RigidBodyAPI(body);dynamic=api.GetRigidBodyEnabledAttr().Get() is not False;kinematic=api.GetKinematicEnabledAttr().Get() is True
        relative=np.linalg.inv(body_pose)@shape_matrix if body_path else shape_matrix;vertices=(np.c_[vertices,np.ones(len(vertices))]@relative.T)[:,:3]
        structural_role,metadata=_source_roles(prim)
        rows.append({'path':name,'role':'robot' if name==robot_root or name.startswith(robot_root+'/') else 'environment','structural_role':structural_role,'source_metadata':metadata,'rigid_body_path':body_path,'rigid_body_name':body.GetName() if body_path else None,'canonical_entity_id':_entity_id(name,registry),'vertices':vertices,'triangles':triangles,'representation':representation,'vertex_frame':'rigid_body_local' if body_path else 'world','authored_body_world_matrix':body_pose if body_path else None,'requires_native_body_pose':dynamic,'authored_body_kinematic':kinematic,'conservatism':conservatism})
    if path is not None and file_sha256(path)!=observed:raise UnknownCollisionGeometry('source stage changed while collision geometry was read')
    return {'schema':'fede.eal.source_collision_geometry.v1','stage_path':str(path) if path is not None else None,'stage_sha256':observed,'records':rows,'unsupported':[],'source': 'enabled collision geometry; no authored visibility filtering','native_qualification':False}


def read_compiled_geometry(scene_manifest_path,*,expected_stage_sha256=None):
    """Verify an immutable package and resolve canonical IDs from its sidecar."""
    import json
    from .scenes.generator import load_scene
    path=Path(scene_manifest_path).resolve();manifest=load_scene(path);root=path.parent;stage=root/manifest['root_usd'];native=json.loads((root/manifest['sidecars']['native_manifest']).read_text());registry={row['id']:row['prim_path'] for name in ('bins','products','inventory_products','dynamic_distractors') for row in native.get(name,[])}
    expected=file_sha256(stage)
    if expected_stage_sha256 is not None and expected!=expected_stage_sha256:raise UnknownCollisionGeometry('requested compiled stage differs from verified package')
    result=read_collision_geometry(stage,expected,entity_roots=registry);result['scene_content_hash']=manifest['scene_content_hash'];result['canonical_entity_roots']=registry
    mapping=json.loads((root/manifest['sidecars']['map_geometry']).read_text())
    ground=mapping.get('ground_collision')
    result['ground_collision']=ground
    result['ground_classification_status']='verified_frozen_compiler' if ground is not None else 'unknown_legacy_package_without_ground_collision'
    if ground is not None:
        lookup={row['path']:row for row in result['records']}
        for item in ground:
            if (item.get('role')!='ground' or item.get('classification_source')!='frozen_compiler_ground_classification'
                    or item.get('prim_path') not in lookup):raise UnknownCollisionGeometry('frozen ground role does not identify an enabled collision shape')
            record=lookup[item['prim_path']]
            if record['role']=='robot' or record['requires_native_body_pose']:raise UnknownCollisionGeometry('ground registry cannot authorize a dynamic or robot collider')
            record['structural_role']='ground';record['structural_role_source']='frozen_compiler_ground_classification'
    return result


def world_body_poses(world_fact,records):
    """Map recorded dynamic entity state to its exact native rigid root path.

    Machine articulations use the recorded native link tensor readback. The
    robot remains separate: its caller supplies native-source FK of measured
    joints. Missing executing body poses remain unknown in ``place_record``.
    """
    states={**world_fact.get('tote_exchange',{}).get('bins',{}),**world_fact.get('tote_exchange',{}).get('products',{}),**world_fact.get('inventory_products',{}),**world_fact.get('dynamic_distractors',{})};out={}
    for row in records:
        identity=row.get('canonical_entity_id');root=row.get('rigid_body_path')
        if root and identity in states:out[root]=_pose(states[identity])
    for station in world_fact.get('elevation_stations',{}).values():
        for root,state in station.get('native_body_poses',{}).items():
            if not isinstance(root,str) or not root.startswith('/World/'):
                raise UnknownCollisionGeometry('native machine body path is malformed')
            out[root]=_pose(state)
    return out


def place_record(record,actual_body_poses):
    """Return a new world-space shape using native dynamic transforms only."""
    root=record.get('rigid_body_path');points=_points(record['vertices'])
    if root:
        if root in actual_body_poses:pose=_pose(actual_body_poses[root])
        elif record.get('requires_native_body_pose'):raise UnknownCollisionGeometry('missing native body-root pose: '+root)
        else:pose=_pose(record['authored_body_world_matrix'])
        points=points@pose[:3,:3].T+pose[:3,3]
    return {**record,'vertices':points,'vertex_frame':'world'}


def convex_hull(points):
    points=np.unique(_points(points),axis=0)
    if len(points)<4 or np.linalg.matrix_rank(points-points[0],tol=1e-10)<3:raise UnknownCollisionGeometry('planar/degenerate geometry cannot be invented as a solid convex hull')
    try:hull=ConvexHull(points)
    except QhullError as error:raise UnknownCollisionGeometry('source convex hull cannot be constructed') from error
    return {'vertices':points[hull.vertices],'planes':hull.equations,'bounds':np.array([points.min(0),points.max(0)])}


def _margin(value):
    if isinstance(value,bool) or not math.isfinite(value) or value<0 or value>.05:raise ValueError('planning clearance margin must be finite and between0 and50mm')
    return float(value)


def convex_intersection(first,second,*,margin_m=0.):
    """Convex halfspace feasibility, with at most the declared total margin."""
    margin=_margin(margin_m)
    if np.any(first['bounds'][1]+margin<second['bounds'][0]) or np.any(second['bounds'][1]+margin<first['bounds'][0]):return None
    a=np.r_[first['planes'][:,:3],second['planes'][:,:3]];b=-np.r_[first['planes'][:,3],second['planes'][:,3]]+margin/2
    result=linprog([0.,0.,0.],A_ub=a,b_ub=b,bounds=[(None,None)]*3,method='highs')
    if result.status not in (0,2):raise UnknownCollisionGeometry('convex feasibility solver did not establish intersection or separation')
    return result.x.tolist() if result.success else None


def clip_triangle(triangle,planes,*,margin_m=0.):
    """Clip a real triangle against convex halfspaces, retaining a thin plane."""
    margin=_margin(margin_m);triangle=np.asarray(triangle,dtype=float);planes=np.asarray(planes,dtype=float)
    if triangle.shape!=(3,3) or planes.ndim!=2 or planes.shape[1]!=4 or not np.isfinite(triangle).all() or not np.isfinite(planes).all():raise UnknownCollisionGeometry('malformed triangle or convex planes')
    polygon=triangle.copy()
    for plane in planes[np.any(triangle@planes[:,:3].T+planes[:,3]>margin,axis=0)]:
        output=[];previous=polygon[-1];pd=float(previous@plane[:3]+plane[3]-margin)
        for current in polygon:
            cd=float(current@plane[:3]+plane[3]-margin)
            if (pd<=1e-11)!=(cd<=1e-11):output.append(previous+(current-previous)*(pd/(pd-cd)))
            if cd<=1e-11:output.append(current)
            previous,pd=current,cd
        if not output:return None
        polygon=np.asarray(output)
    return polygon


def convex_mesh_intersections(hull,vertices,triangles,*,margin_m=0.,max_witnesses=1):
    """Exact-source triangle surface checks; no fake thickness or mesh hull.

    This is a surface intersection test. Closed-solid containment and robot
    self-collision are separate caller responsibilities. A sampled sweep needs
    a displacement bound smaller than its conservative clearance margin.
    """
    margin=_margin(margin_m);vertices=_points(vertices);indices=np.asarray(triangles)
    if indices.ndim!=2 or indices.shape[1]!=3 or not indices.size or indices.dtype.kind not in 'iu' or indices.min()<0 or indices.max()>=len(vertices):raise UnknownCollisionGeometry('invalid native mesh triangles')
    if type(max_witnesses) is not int or max_witnesses<1:raise ValueError('at least one intersection witness must be requested')
    points=vertices[indices];lower=points.min(1);upper=points.max(1);possible=np.flatnonzero(np.all(upper>=hull['bounds'][0]-margin,axis=1)&np.all(lower<=hull['bounds'][1]+margin,axis=1));out=[]
    for index in possible:
        triangle=points[index];signed=triangle@hull['planes'][:,:3].T+hull['planes'][:,3]
        if np.any(np.all(signed>margin+1e-11,axis=0)):continue
        polygon=clip_triangle(triangle,hull['planes'],margin_m=margin)
        if polygon is not None:
            out.append({'triangle_index':int(index),'intersection_witness_xyz':polygon.mean(0).tolist()})
            if len(out)>=max_witnesses:break
    return out


def intersect_record(robot_hull,placed_record,*,margin_m=0.,max_witnesses=1):
    """One explicit dispatch; planar/none surfaces never become fake solids."""
    if placed_record.get('vertex_frame')!='world':raise UnknownCollisionGeometry('collision record must be placed in the actual world frame')
    if placed_record['representation']=='none':
        if placed_record.get('triangles') is None:raise UnknownCollisionGeometry('triangle collision source is missing its real faces')
        return convex_mesh_intersections(robot_hull,placed_record['vertices'],placed_record['triangles'],margin_m=margin_m,max_witnesses=max_witnesses)
    if placed_record['representation'] not in {'convexHull','analytic_box','outer64gon_cylinder'}:raise UnknownCollisionGeometry('unsupported source collision representation')
    witness=convex_intersection(robot_hull,convex_hull(placed_record['vertices']),margin_m=margin_m)
    return [] if witness is None else [{'intersection_witness_xyz':witness}]
