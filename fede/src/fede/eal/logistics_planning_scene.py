"""Read-only planning scene using FEDE's existing collision geometry reader.

Uses native body readback for every dynamic collider. Retains actual triangle
surfaces and convex shapes; tote/shelf cavities are not filled with a bbox.
World facts are authorized offline inputs. No native state or predicate writes.
"""
from __future__ import annotations
import copy
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .logistics_planning_models import digest
from .logistics_carry import contained_members,shape_spheres
from .source_collision_geometry import read_collision_geometry, place_record


def _collider_ancestors(colliders):
    """Index the proper USD prim ancestors once per rebuilt geometry cache."""
    ancestors = set()
    for collider in colliders:
        cursor = collider
        while cursor:
            ancestors.add(cursor)
            cursor = cursor.rpartition('/')[0]
    return ancestors


def _touches_collider(prim, colliders, ancestors):
    """Test the same ancestor/descendant overlap in O(prim path depth)."""
    if prim in ancestors:
        return True
    cursor = prim.rpartition('/')[0]
    while cursor:
        if cursor in colliders:
            return True
        cursor = cursor.rpartition('/')[0]
    return False


def scene_geometry(skills, stage, roots):
    """Cache rigid source shapes, invalidating on USD geometry changes.

    Native body poses are always read separately. Discarding unused vertices
    from a convex hull changes neither its surface nor its collision volume.
    """
    from pxr import Tf,Usd
    key=(id(stage),tuple(sorted(roots.items())))
    cached=getattr(skills,'_planning_source_geometry',None)
    if cached is None or cached['key']!=key:
        if cached is not None:cached['notice'].Revoke()
        cached={'key':key,'dirty':True,'revision':0,'body_roots':set(),'colliders':set(),
                'collider_ancestors':set()}
        def changed(notice,sender):
            invalidate=bool(notice.GetResyncedPaths())
            if not invalidate:
                for path in notice.GetChangedInfoOnlyPaths():
                    prim=str(path.GetPrimPath());name=path.name
                    if prim in cached['body_roots'] and name in {
                        'xformOp:translate','xformOp:orient','xformOp:rotateXYZ','xformOpOrder'}:
                        continue
                    if _touches_collider(prim,cached['colliders'],cached['collider_ancestors']):
                        invalidate=True
                        break
            if invalidate:
                cached['dirty']=True;cached['revision']+=1
        cached['callback']=changed  # Tf holds the Python callable weakly.
        cached['notice']=Tf.Notice.Register(Usd.Notice.ObjectsChanged,changed,stage)
        skills._planning_source_geometry=cached
    if cached['dirty']:
        version=cached['revision']
        source=read_collision_geometry(stage=stage,entity_roots=roots)
        for row in source['records']:
            if row['representation']=='none':continue
            vertices=np.asarray(row['vertices']);hull=ConvexHull(vertices)
            faces=hull.simplices.copy()
            for i,face in enumerate(faces):
                a,b,c=vertices[face]
                if np.dot(np.cross(b-a,c-a),hull.equations[i,:3])<0:faces[i]=face[::-1]
            used=np.unique(faces);indices=np.full(len(vertices),-1,dtype=int);indices[used]=np.arange(len(used))
            row.update(vertices=vertices[used],triangles=indices[faces],planning_exact_convex_hull=True,
                       source_vertex_count=len(vertices))
        if cached['revision']!=version:
            raise ValueError('native collision geometry changed while its shapes were read')
        colliders={row['path'] for row in source['records']}
        cached.update(source=source,dirty=False,
            body_roots={row['rigid_body_path'] for row in source['records'] if row['rigid_body_path']},
            colliders=colliders,collider_ancestors=_collider_ancestors(colliders))
    return cached['source']


def native_body_poses(skills, paths):
    """Read current PhysX rigid transforms; never expose or mutate the views."""
    from isaacsim.core.prims import RigidPrim
    key = tuple(sorted(set(paths)))
    if not key:
        return {}
    native = skills.native
    backend = getattr(native,'backend',None)
    world = backend.world if backend is not None else native.world
    views = getattr(skills,'_planning_body_views',None)
    if views is None:
        views = skills._planning_body_views = {}
    if key not in views:
        view = RigidPrim(prim_paths_expr=list(key),name='fede_planning_readback_'+str(len(views)),reset_xform_properties=False)
        view.initialize(world.physics_sim_view)
        views[key] = view
    view = views[key]
    positions,quaternions = view.get_world_poses()
    if hasattr(positions,'detach'): positions=positions.detach().cpu().numpy()
    if hasattr(quaternions,'detach'): quaternions=quaternions.detach().cpu().numpy()
    actual_paths = list(view.prim_paths)
    if (set(actual_paths)!=set(key) or len(actual_paths)!=len(key)
            or np.asarray(positions).shape!=(len(key),3) or np.asarray(quaternions).shape!=(len(key),4)
            or not np.isfinite(positions).all() or not np.isfinite(quaternions).all()):
        raise ValueError('native rigid body readback is incomplete')
    result = {}
    for path,pos,q in zip(actual_paths,positions,quaternions):
        if not np.isclose(np.linalg.norm(q),1.,atol=1e-5):
            raise ValueError('native rigid body quaternion is invalid')
        tf=np.eye(4); tf[:3,3]=pos; tf[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix()
        result[path]=tf
    return result


def capture(skills):
    native = skills.native
    stage = getattr(native, 'stage', None) or getattr(getattr(native, 'world', None), 'stage', None)
    if stage is None and hasattr(native, 'backend'): stage = native.backend.stage
    if stage is None: raise ValueError('current native USD stage is unavailable')
    base = skills._base()
    inverse = np.linalg.inv(base)
    objects = native.evaluation_state().get('objects', {})
    manifest = native.manifest.get('objects', {})
    if not isinstance(manifest, dict): raise ValueError('native object manifest is unavailable')
    roots = {identity:item['prim_path'] for identity,item in manifest.items()}
    source = scene_geometry(skills,stage,roots)
    actual, held = {}, {}
    backend = getattr(native, 'backend', None)
    for identity, state in objects.items():
        if identity not in roots: continue
        q = state.get('quaternion_wxyz')
        if q is None:
            xyzw = state['quaternion_xyzw']; q = [xyzw[3],*xyzw[:3]]
        tf = np.eye(4); tf[:3,3] = state['position']
        tf[:3,:3] = Rotation.from_quat(np.roll(q,-1)).as_matrix()
        actual[roots[identity]] = tf
        hands = state.get('held_by') or state.get('hand_contacts', [])
        arms = [arm for arm in ('left','right') if any(arm in str(hand) for hand in hands)]
        if arms: held[roots[identity]] = arms
    contained=contained_members({identity:held[root] for identity,root in roots.items() if root in held},
        objects,skills.owner._knowledge.get('native_manifest',native.manifest),skills.owner._knowledge.get('task',{}))
    for identity,membership in contained.items():
        if identity not in roots:
            raise ValueError('contained cargo lacks enabled source geometry: '+identity)
        held[roots[identity]]=membership['arms']
    # Reuse already initialized native body views for articulated objects whose
    # rigid root differs from their semantic root. Missing readback fails closed.
    for row in source['records']:
        root = row['rigid_body_path']
        identity = row['canonical_entity_id']
        if row['role']=='robot' or not row['requires_native_body_pose'] or root in actual: continue
        view = None
        if backend is not None: view = getattr(backend,'bodies',{}).get(identity)
        if view is None:
            entry = getattr(native,'_views',{}).get(identity)
            if entry is not None: view = entry[0]
        path = getattr(view,'prim_path',None)
        if view is not None and path == root:
            pos,q = view.get_world_pose(); tf=np.eye(4); tf[:3,3]=pos
            tf[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix(); actual[root]=tf
    unknown = sorted({row['rigid_body_path'] for row in source['records'] if row['role']!='robot'
                      and row['requires_native_body_pose'] and row['rigid_body_path'] not in actual})
    if unknown:
        actual.update(native_body_poses(skills,unknown))
    scene, parts = [], {path:[] for path in held}
    for row in source['records']:
        if row['role']=='robot': continue
        placed = place_record(row,actual)
        points = np.asarray(placed['vertices'])
        root = next((p for p in held if row['path']==p or row['path'].startswith(p+'/')),None)
        if root:
            carrier = held[root][0]
            parts[root].extend(shape_spheres(row,actual,skills._end_pose(carrier)))
            continue
        vertices = points @ inverse[:3,:3].T + inverse[:3,3]
        if row['representation']=='none' or row.get('planning_exact_convex_hull'):
            faces = np.asarray(row['triangles'],dtype=int)
        else:
            hull = ConvexHull(vertices)
            faces = hull.simplices.copy()
            for i,face in enumerate(faces):
                a,b,c = vertices[face]
                if np.dot(np.cross(b-a,c-a), hull.equations[i,:3]) < 0:
                    faces[i] = face[::-1]
        used=np.unique(faces);indices=np.full(len(vertices),-1,dtype=int);indices[used]=np.arange(len(used))
        vertices,faces=vertices[used],indices[faces]
        scene.append({'name':row['path'],'vertices':vertices.tolist(),'faces':faces.tolist(),
                      'representation':row['representation']})
    attachments=[]
    for path,arms in held.items():
        if not parts[path]: raise ValueError('held object has no native collision geometry')
        identity = next(identity for identity,root in roots.items() if root==path)
        attachments.append({'object_id':identity,'prim_path':path,'arms':arms,'carrier':arms[0],'spheres':parts[path],
            'carrier_from_object':(np.linalg.inv(skills._end_pose(arms[0])) @ actual[path]).tolist(),
            'source':('native containment in grasped tote; rigid carry is a planning hypothesis' if identity in contained
                      else 'native hand-object contact; rigid carry is a planning hypothesis'),
            'contained_by':contained.get(identity,{}).get('container_id'),
            'sphere_cover':'source body-frame boxes, rigidly transformed to carrier TCP; conservative solid cover',
            'grasp_verified':False})
    context={'base':base.tolist(),'joint_positions':skills._measured_joints(), 'scene':scene,'attachments':attachments,
             'information_channel':'world_fact','source':'latest_native_body_readback_and_enabled_source_collision_geometry'}
    context['scene_hash']=digest({'scene':scene,'attachments':attachments})
    return copy.deepcopy(context)
