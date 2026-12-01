"""G1 engineering navigation through native velocity references only.

Global planning retains every public obstacle and uses the full measured robot
and carried-cargo radius. Final straight docking checks frozen source convex
colliders in 3D; it never deletes the table/rack to make a dock reachable.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .g1_scan_plan import FootMap, native_mjcf_body_frames
from .scenes.embodiments import BENCHMARK, native_profile
from .tiago_exchange_policy import normalize_navigation


def base_matrix(actor):
    odometry = actor['odometry']
    position = np.asarray(odometry['position_xyz'], dtype=float)
    quaternion = np.asarray(odometry['quaternion_xyzw'], dtype=float)
    if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite([*position, *quaternion]).all():
        raise ValueError('missing_finite_native_base_pose')
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    result[:3, 3] = position
    return result


def cargo_corners(state, half_extents):
    half = np.asarray(half_extents, dtype=float)
    if half.shape != (3,) or not np.isfinite(half).all() or min(half) <= 0:
        raise ValueError('missing_source_cargo_dimensions')
    center = np.asarray(state['position'], dtype=float)
    rotation = Rotation.from_quat(state['quaternion_xyzw']).as_matrix()
    points = np.asarray(list(itertools.product(*[[-h, h] for h in half])))
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('missing_finite_native_cargo_pose')
    return points @ rotation.T + center


def deck_contains_cargo(state, half_extents, station, *, margin=.015):
    points = cargo_corners(state, half_extents)
    yaw = station.get('yaw_rad', 0.)
    rotation = np.asarray([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    local = (points[:, :2] - np.asarray(station['center_xyz'][:2])) @ rotation.T
    return bool(np.all(np.abs(local) <= np.asarray(station['dimensions_xyz'][:2]) / 2 - margin))


class SourceEnvelope:
    """Verified frozen shape data, placed at the current native body poses."""
    def __init__(self,navigation,compiled_stage):
        from .source_collision_geometry import read_compiled_geometry,convex_hull
        if (not isinstance(compiled_stage,dict) or compiled_stage.get('access')!='read_only_authored_geometry'
                or not Path(compiled_stage.get('path','')).is_absolute()
                or not Path(compiled_stage.get('package_root','')).is_absolute()):
            raise ValueError('missing_typed_read_only_compiled_stage')
        self.source=read_compiled_geometry(Path(compiled_stage['package_root'])/'scene_manifest.json',
            expected_stage_sha256=compiled_stage['sha256'])
        if self.source.get('ground_classification_status')!='verified_frozen_compiler':
            raise ValueError('unknown_legacy_package_without_frozen_ground_support_paths')
        if Path(self.source['stage_path'])!=Path(compiled_stage['path']).resolve():
            raise ValueError('typed_compiled_stage_path_does_not_match_verified_package')
        profile=native_profile('g1_dex3');declared=profile['native_robot_manifest']
        robot=[row for row in self.source['records'] if row['role']=='robot']
        expected={path for paths in declared['collision_prims'].values() for path in paths}
        if {row['path'] for row in robot}!=expected:
            raise ValueError('compiled_robot_collision_geometry_differs_from_frozen_G1')
        self.hulls=[]
        for row in robot:
            if row['representation']!='convexHull':
                raise ValueError('unsupported_native_G1_robot_collision_representation')
            hull=convex_hull(row['vertices'])
            self.hulls.append((row['rigid_body_name'],row['path'],hull['vertices'],hull['planes']))
        self.robot_paths={row['path'] for row in robot}
        self.foot_paths={path for name,paths in declared['collision_prims'].items()
            if name in {'left_ankle_roll_link','right_ankle_roll_link','left_ankle_pitch_link','right_ankle_pitch_link'} for path in paths}
        self.gripper_paths={path for side in ('left','right') for path in profile['end_effectors'][side]['contact_paths']}
        self.environment=[row for row in self.source['records'] if row['role']!='robot']
        self.public_navigation=normalize_navigation(navigation);self.navigation=normalize_navigation(navigation)
        self.obstacles=[(row['id'],) for row in self.navigation['obstacles']]
        if len({row[0] for row in self.obstacles})!=len(self.obstacles):raise ValueError('duplicate_public_obstacles')
        self.placed=[];self.held_identity=None;self.contained_ids=set();self.support_paths=set();self.contacts=[]
        self.source_stage=dict(compiled_stage)

    def bind(self,delivered,held_identity=None):
        from .source_collision_geometry import world_body_poses,place_record
        from .tasks.tote_exchange import _inside
        world=delivered['world_fact'];records=self.source['records']
        self.bound_base=base_matrix(delivered['robot_observable'])
        poses=world_body_poses(world,records)
        seen_machine_paths=set()
        for station in world.get('elevation_stations',{}).values():
            for path,pose in station.get('native_body_poses',{}).items():
                if (pose.get('native_dtype') not in {'float32','float64'}
                        or pose.get('source')!='active_PhysX_articulation_link_transform_tensors'):
                    raise ValueError('environment_body_pose_requires_actual_native_tensor_provenance')
                if path in seen_machine_paths:raise ValueError('duplicate_native_environment_body_pose')
                seen_machine_paths.add(path)
        self.placed=[place_record(row,poses) for row in self.environment]
        self.placed_bounds=np.asarray([[row['vertices'].min(0),row['vertices'].max(0)] for row in self.placed])
        self.held_identity=held_identity
        self.contacts=world.get('contact_pairs')
        if not isinstance(self.contacts,(list,tuple)) or any(not isinstance(pair,(list,tuple)) or len(pair)!=2 for pair in self.contacts):
            raise ValueError('missing_native_contact_pair_channel_for_source_sweep')
        self.support_paths={row['path'] for row in self.environment if row.get('structural_role')=='ground'}
        manifest=delivered['scene']['manifest']
        self.support_paths.update(config['deck_prim_path'] for config in manifest.get('elevation_stations',{}).values())
        self.contained_ids=set()
        if held_identity:
            spec=delivered['task'];bins=world['tote_exchange']['bins'];goods=world['tote_exchange']['products']
            row=next(row for row in manifest['bins'] if row['id']==held_identity)
            for identity in row.get('expected_product_ids',[]):
                if (identity not in goods or not _inside(goods[identity],bins[held_identity],spec['product_geometry'][identity],
                        spec['bin_geometry'][held_identity],spec['thresholds']['containment_tolerance_m'])):
                    raise ValueError('carried_goods_not_actually_contained:'+identity)
                if goods[identity].get('damaged') is not False or goods[identity].get('recoverable') is not True:
                    raise ValueError('carried_goods_damaged_or_unknown:'+identity)
                self.contained_ids.add(identity)
        # Other dynamic cargo stays in both the full3D test and conservative
        # global map. The carried assembly is covered by its own swept radius.
        dynamic={}
        for row in self.placed:
            identity=row.get('canonical_entity_id')
            if identity and identity!=held_identity and identity not in self.contained_ids:
                dynamic.setdefault(identity,[]).append(row['vertices'])
        self.navigation=normalize_navigation(self.public_navigation)
        for identity,groups in dynamic.items():
            points=np.vstack(groups);low,high=points.min(0),points.max(0)
            self.navigation['obstacles'].append({'id':'native_dynamic:'+identity,'center_xyz':((low+high)/2).tolist(),
                'dimensions_xyz':np.maximum(high-low,1e-6).tolist(),'yaw_degrees':0.,
                'geometry_source':'actual_native_root_pose_and_verified_source_colliders'})

    def frames(self,actor):
        names,positions=actor['joint_names'],actor['joint_positions']
        if len(names)!=len(positions) or len(set(names))!=len(names) or not np.isfinite(positions).all():
            raise ValueError('invalid_native_G1_joint_encoders')
        frames,missing=native_mjcf_body_frames(dict(zip(names,positions)),BENCHMARK/'assets/robot/g1_grasp/g1_closd_grasp_deploy.xml')
        if missing or any(name not in frames for name,*_ in self.hulls):raise ValueError('missing_native_source_collision_FK')
        return frames

    def measured_parts(self,actor,*,base=None):
        base=base_matrix(actor) if base is None else base
        return [(path,points,planes,base@frames[name]) for frames in [self.frames(actor)] for name,path,points,planes in self.hulls]

    def radius(self,actor,cargo=None,half_extents=None,*,margin=.08):
        base=base_matrix(actor)
        vertices=[(points@transform[:3,:3].T+transform[:3,3])[:,:2] for _,points,_,transform in self.measured_parts(actor)]
        if cargo is not None:
            actual=[row['vertices'] for row in self.placed if row.get('canonical_entity_id')==self.held_identity]
            if actual:
                move=base@np.linalg.inv(self.bound_base)
                vertices.append((np.vstack(actual)@move[:3,:3].T+move[:3,3])[:,:2])
            else:vertices.append(cargo_corners(cargo,half_extents)[:,:2])
        return max(float(np.linalg.norm(points-base[:2,3],axis=1).max()) for points in vertices)+margin

    def _intentional_contact(self,robot_path,record):
        if record['path'] in self.support_paths and robot_path in self.foot_paths:
            return True
        if (self.held_identity is None or record.get('canonical_entity_id')!=self.held_identity
                or robot_path not in self.gripper_paths):
            return False
        return any((a==robot_path or a.startswith(robot_path+'/')) and (b==record['path'] or b.startswith(record['path']+'/'))
            or (b==robot_path or b.startswith(robot_path+'/')) and (a==record['path'] or a.startswith(record['path']+'/')) for a,b in self.contacts)

    def clear(self,actor,*,base=None,cargo=None,half_extents=None,margin=.003):
        from .source_collision_geometry import convex_hull,intersect_record
        parts=self.measured_parts(actor,base=base)
        effective=base_matrix(actor) if base is None else base
        moved=effective@np.linalg.inv(getattr(self,'bound_base',base_matrix(actor)))
        if cargo is not None:
            actual=[row['vertices'] for row in self.placed if row.get('canonical_entity_id')==self.held_identity]
            vertices=np.vstack(actual) if actual else cargo_corners(cargo,half_extents)
            vertices=vertices@moved[:3,:3].T+moved[:3,3]
            hull=convex_hull(vertices)
            parts.append(('carried_assembly_outer_bound',hull['vertices'],hull['planes'],np.eye(4)))
        bounds=self.placed_bounds.copy()
        moving_records={}
        for index,record in enumerate(self.placed):
            identity=record.get('canonical_entity_id')
            if self.held_identity and (identity==self.held_identity or identity in self.contained_ids):
                transformed=record['vertices']@moved[:3,:3].T+moved[:3,3]
                moving_records[index]={**record,'vertices':transformed}
                bounds[index]=[transformed.min(0),transformed.max(0)]
        for path,points,planes,transform in parts:
            vertices=points@transform[:3,:3].T+transform[:3,3]
            hull={'vertices':vertices,'planes':np.c_[planes[:,:3]@transform[:3,:3].T,
                planes[:,3]-(planes[:,:3]@transform[:3,:3].T)@transform[:3,3]],
                'bounds':np.asarray([vertices.min(0),vertices.max(0)])}
            possible=np.flatnonzero(np.all(bounds[:,1]>=hull['bounds'][0]-margin,axis=1)
                &np.all(bounds[:,0]<=hull['bounds'][1]+margin,axis=1))
            for index in possible:
                record=self.placed[index];identity=record.get('canonical_entity_id')
                if path=='carried_assembly_outer_bound' and self.held_identity is not None and (identity==self.held_identity or identity in self.contained_ids):
                    continue  # self-pair or proven contained cargo, never another box/product
                if path!='carried_assembly_outer_bound' and self._intentional_contact(path,record):continue
                placed=moving_records.get(index,record)
                if intersect_record(hull,placed,margin_m=margin):
                    return False,{'robot_or_cargo_collider':path,'environment_collider':record['path']}
        return True,None

    def straight(self,actor,goal_xy,goal_yaw,*,cargo=None,half_extents=None):
        measured=base_matrix(actor);yaw=math.atan2(measured[1,0],measured[0,0])
        angle=(goal_yaw-yaw+math.pi)%(2*math.pi)-math.pi
        distance=math.dist(measured[:2,3],goal_xy)
        radius=self.radius(actor,cargo,half_extents)
        # Source sweep displacement is at most2mm per sample, smaller than
        # its declared3mm clearance. Native execution still requires feedback.
        count=max(1,math.ceil((distance+radius*abs(angle))/.002))
        for t in np.linspace(0,1,count+1):
            candidate=measured.copy();candidate[:2,3]=(1-t)*measured[:2,3]+t*np.asarray(goal_xy)
            candidate[:3,:3]=Rotation.from_euler('z',t*angle).as_matrix()@measured[:3,:3]
            clear,collision=self.clear(actor,base=candidate,cargo=cargo,half_extents=half_extents)
            if not clear:raise ValueError('source_linear_dock_collision:'+str(collision))


class NativeNavigator:
    """Finite holonomic source-bounded route; reached uses actual encoders."""
    def __init__(self, envelope, actor, goal_xy, goal_yaw, motion, *, cargo=None, half_extents=None, elevated=False,
                 straight=False, maximum_speed=None):
        self.envelope, self.motion = envelope, motion
        self.goal, self.yaw = np.asarray(goal_xy, dtype=float), float(goal_yaw)
        self.cargo, self.half_extents = cargo, half_extents
        self.elevated = elevated
        self.radius = envelope.radius(actor, cargo, half_extents)
        base = base_matrix(actor)
        if straight:
            envelope.straight(actor, goal_xy, goal_yaw, cargo=cargo, half_extents=half_extents)
            self.path = [base[:2, 3].tolist(), self.goal.tolist()]
        else:
            self.path = FootMap(envelope.navigation, radius=self.radius).route(base[:2, 3], self.goal)
        self.index, self.settled_since = 1, None
        self.loaded = cargo is not None
        self.speed = min(motion.loaded_drive_speed if self.loaded else motion.drive_speed,
                         maximum_speed if maximum_speed is not None else math.inf)
        self.turn = motion.loaded_turn_speed if self.loaded else motion.turn_speed
        self.progress_time = float(actor['sim_time'])
        self.progress_distance = sum(math.dist(a,b) for a,b in itertools.pairwise(self.path))
        measured_yaw = math.atan2(base[1, 0], base[0, 0])
        self.yaw_progress_error = abs((self.yaw-measured_yaw+math.pi) % (2*math.pi)-math.pi)
        self.yaw_progress_time = self.progress_time
        self.report = {'path': self.path, 'radius_m': self.radius,
            'all_public_obstacle_ids': [row[0] for row in envelope.obstacles], 'native_verified': False}

    def command(self, actor, *, cargo=None):
        base = base_matrix(actor)
        current = base[:2, 3]
        clear, collision = self.envelope.clear(actor, cargo=cargo, half_extents=self.half_extents)
        if not clear:
            raise ValueError('actual_source_footprint_blocked:' + str(collision))
        while self.index < len(self.path)-1 and math.dist(current, self.path[self.index]) < .08:
            self.index += 1
        target = np.asarray(self.path[self.index])
        delta = target - current
        distance = float(np.linalg.norm(delta))
        final_distance = math.dist(current, self.goal)
        measured_yaw = math.atan2(base[1, 0], base[0, 0])
        error = (self.yaw - measured_yaw + math.pi) % (2 * math.pi) - math.pi
        odometry = actor['odometry']
        velocity = odometry.get('pose_window_velocity_xyz')
        if not odometry.get('pose_window_ready') or velocity is None or not np.isfinite(velocity).all():
            raise ValueError('missing_actual_native_pose_velocity_window')
        stopped = math.hypot(*velocity[:2]) <= .025
        reached = final_distance < .04 and abs(error) < .08 and stopped
        now = float(actor['sim_time'])
        if reached:
            if self.settled_since is None:
                self.settled_since = now
            return [0., 0., 0.], now-self.settled_since >= .5
        self.settled_since = None
        speed = min(self.speed, max(self.motion.min_close_speed, distance * self.motion.close_gain)) if final_distance >= .035 else 0.
        turn=self.turn
        if self.loaded and final_distance<=self.motion.loaded_approach_distance:
            speed=min(speed,self.motion.loaded_approach_drive_speed)
            turn=min(turn,self.motion.loaded_approach_turn_speed)
        remaining=distance+sum(math.dist(a,b) for a,b in itertools.pairwise(self.path[self.index:]))
        if final_distance < .04:
            self.progress_distance,self.progress_time=remaining,now
        elif remaining < self.progress_distance-.01:
            self.progress_distance,self.progress_time=remaining,now
        elif now-self.progress_time>=15.:
            raise ValueError('native_navigation_no_measured_progress_for_15s')
        # Translation cannot renew a stalled heading's clock, and turning
        # cannot renew a stalled route's clock. Each needs measured progress
        # until its original arrival tolerance has actually been reached.
        if abs(error) < .08:
            self.yaw_progress_error,self.yaw_progress_time=abs(error),now
        elif abs(error) < self.yaw_progress_error-.01:
            self.yaw_progress_error,self.yaw_progress_time=abs(error),now
        elif now-self.yaw_progress_time>=15.:
            raise ValueError('native_navigation_no_measured_yaw_progress_for_15s')
        if self.elevated:
            limit = actor['elevation_stations']['shelf_lift']['max_elevated_base_speed_m_s']
            speed = min(speed, limit * .85)
        local = np.asarray([[math.cos(measured_yaw),math.sin(measured_yaw)],[-math.sin(measured_yaw),math.cos(measured_yaw)]]) @ delta
        velocity = local * speed / max(distance, 1e-9)
        yaw_velocity = float(np.clip(error, -turn, turn))
        if abs(error) >= .08:
            # Honor the existing actuator dead-zone floor without exceeding
            # either the normal or loaded/approach source speed cap.
            yaw_velocity = math.copysign(min(turn,max(self.motion.min_turn_speed,abs(error))),error)
        return [float(velocity[0]), float(velocity[1]), yaw_velocity], False


def _candidate_pose(actor, xy, yaw, cargo):
    measured=base_matrix(actor); predicted=measured.copy();predicted[:2,3]=xy
    delta=yaw-math.atan2(measured[1,0],measured[0,0])
    predicted[:3,:3]=Rotation.from_euler('z',delta).as_matrix()@measured[:3,:3]
    candidate={**actor,'odometry':{**actor['odometry'],'position_xyz':predicted[:3,3].tolist(),
        'quaternion_xyzw':Rotation.from_matrix(predicted[:3,:3]).as_quat().tolist()}}
    if cargo is None:return candidate,None
    transform=predicted@np.linalg.inv(measured)
    moved={**cargo,'position':(transform[:3,:3]@np.asarray(cargo['position'])+transform[:3,3]).tolist(),
        'quaternion_xyzw':Rotation.from_matrix(transform[:3,:3]@Rotation.from_quat(cargo['quaternion_xyzw']).as_matrix()).as_quat().tolist()}
    return candidate,moved


class DockNavigator:
    """Exact source egress, conservative all-obstacle transit, exact ingress.

    A close manipulation stance can lie inside the coarse inflated map while
    its true source hull is clear. Only a separately checked straight segment
    may leave that stance; the global map and every obstacle remain unchanged.
    """
    def __init__(self,envelope,actor,goal_xy,goal_yaw,motion,*,cargo=None,half_extents=None):
        self.envelope,self.motion,self.half_extents=envelope,motion,half_extents
        self.goal,self.yaw=np.asarray(goal_xy),goal_yaw
        measured=base_matrix(actor);self.start_yaw=math.atan2(measured[1,0],measured[0,0])
        backward=-np.asarray([math.cos(self.start_yaw),math.sin(self.start_yaw)])
        forward=np.asarray([math.cos(goal_yaw),math.sin(goal_yaw)])
        radius=envelope.radius(actor,cargo,half_extents)
        footprint=FootMap(envelope.navigation,radius=radius)
        errors=[];selected=None
        for escape in (0.,.35,.55,.8,1.,1.3,1.6):
            start=measured[:2,3]+backward*escape
            if not footprint.free(start):continue
            try:
                envelope.straight(actor,start,self.start_yaw,cargo=cargo,half_extents=half_extents)
                candidate,moved=_candidate_pose(actor,start,self.start_yaw,cargo)
                for retreat in (.35,.55,.8,1.,1.3,1.6):
                    end=self.goal-forward*retreat
                    try:
                        route=footprint.route(start,end)
                        at_end,end_cargo=_candidate_pose(candidate,end,goal_yaw,moved)
                        envelope.straight(at_end,self.goal,goal_yaw,cargo=end_cargo,half_extents=half_extents)
                        selected=(start,end,route,escape);break
                    except ValueError as exc:errors.append(str(exc))
                if selected is not None:break
            except ValueError as exc:errors.append(str(exc))
        if selected is None:raise ValueError('no_obstacle_preserving_egress_transit_and_dock:'+str(errors[-6:]))
        self.start,self.end,route,escape=selected
        self.stage='egress' if escape>.02 else 'transit'
        self.current=None
        self.report={'path':[measured[:2,3].tolist(),*route,self.goal.tolist()],
            'radius_m':radius,'egress_m':escape,'all_public_obstacle_ids':[row[0] for row in envelope.obstacles],
            'plan':'exact_source_egress_then_global_inflated_map_then_exact_source_linear_dock',
            'native_verified':False}

    def command(self,actor,*,cargo=None):
        if self.current is None:
            xy,yaw=(self.start,self.start_yaw) if self.stage=='egress' else (self.end,self.yaw) if self.stage=='transit' else (self.goal,self.yaw)
            self.current=NativeNavigator(self.envelope,actor,xy,yaw,self.motion,cargo=cargo,
                half_extents=self.half_extents,straight=self.stage!='transit')
        velocity,reached=self.current.command(actor,cargo=cargo)
        if reached and self.stage!='dock':
            self.stage='transit' if self.stage=='egress' else 'dock'
            self.current=None
            return [0.,0.,0.],False
        return velocity,reached


# Public entry retains its name; the complete composite includes final dock.
def staging_for_dock(envelope,actor,dock_xy,yaw,motion,*,cargo=None,half_extents=None):
    return DockNavigator(envelope,actor,dock_xy,yaw,motion,cargo=cargo,half_extents=half_extents)
