"""Read-only membership of goods inside a currently grasped native tote.

Reuses the frozen tote task's geometric containment predicate. Membership is
only a carry hypothesis: every object must still follow through physical
contacts during execution. No pose, attachment joint or task state is written.
"""
from __future__ import annotations

import numpy as np


def shape_spheres(record,actual_body_poses,world_from_tcp,*,pitch=.1):
    """Cover a source shape in its body frame, then place spheres at the TCP.

    Covering a rotated wall's TCP-aligned box creates a large fictitious solid
    and orientation-dependent capacity. This rigid transform retains the same
    conservative source-body cover at every wrist orientation.
    """
    from .source_collision_geometry import place_record
    from .logistics_planning_models import cover_box
    place_record(record,actual_body_poses)  # Reuse native-pose validation.
    points=np.asarray(record['vertices'],dtype=float)
    root=record.get('rigid_body_path')
    body=(actual_body_poses.get(root,record.get('authored_body_world_matrix')) if root else np.eye(4))
    relative=np.linalg.inv(np.asarray(world_from_tcp))@np.asarray(body)
    scale=float(np.linalg.norm(relative[:3,:3],ord=2))
    result=cover_box(points.min(0),points.max(0),pitch=pitch)
    for sphere in result:
        sphere['center']=(relative[:3,:3]@sphere['center']+relative[:3,3]).tolist()
        sphere['radius']*=scale
    return result


def contained_members(held,objects,manifest,task_spec):
    """Return actual contained product IDs and their observed tote/carriers.

    Expected goods which are spilled stay in the world collision scene. Both
    task products and the source manifest's separate inventory channel retain
    their original dimensions; neither IDs nor bounds are inferred from names.
    """
    from .tasks.tote_exchange import _inside
    bins={row['id']:row for row in manifest.get('bins',[])}
    result={}
    for tote_id,arms in held.items():
        expected=bins.get(tote_id,{}).get('expected_product_ids',[])
        if not expected:
            continue
        tote=objects[tote_id]
        geometry={**manifest.get('product_geometry',{}),**manifest.get('inventory_product_geometry',{}),
                  **task_spec.get('product_geometry',{})}
        bin_geometry={**manifest.get('bin_geometry',{}),**task_spec.get('bin_geometry',{})}
        tolerance=task_spec['thresholds']['containment_tolerance_m']
        for product_id in expected:
            if product_id not in objects or product_id not in geometry:
                raise ValueError('grasped tote contents lack native pose or source geometry: '+product_id)
            if _inside(objects[product_id],tote,geometry[product_id],bin_geometry[tote_id],tolerance):
                if product_id in held:
                    continue  # An explicit hand contact takes precedence.
                if product_id in result:
                    raise ValueError('ambiguous native cargo membership: '+product_id)
                result[product_id]={'container_id':tote_id,'arms':list(arms),
                    'source':'frozen_native_containment_predicate_at_measured_poses',
                    'rigid_follow_verified':False}
    return result
