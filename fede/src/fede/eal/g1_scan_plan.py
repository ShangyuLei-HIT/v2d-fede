"""Finite G1 scan candidates from delivered optics and authored label geometry.

Only native navigation/elevation/terminal actions may execute these hypotheses.
Projection, source-hull and reference-time predictions never accept a barcode
read; live PhysX rays and native receipt timestamps retain that authority.
"""
from __future__ import annotations
import copy,itertools,math
import numpy as np
from scipy.spatial.transform import Rotation
from .g1_kinematics import G1Kinematics
from .scenes.embodiments import BENCHMARK
from .tiago_exchange_policy import astar_path,normalize_navigation

SCHEMA='fede.eal.g1_fixed_camera_scan_plan.v1'
READ_TTL_S=60.


def vector(value,n,name):
    result=np.asarray(value,dtype=float)
    if result.shape!=(n,) or not np.isfinite(result).all():raise ValueError('unknown_invalid_'+name)
    return result


def matrix(value,name):
    result=np.asarray(value,dtype=float)
    if (result.shape!=(4,4) or not np.isfinite(result).all() or not np.allclose(result[3],[0,0,0,1],atol=1e-10)
            or not np.allclose(result[:3,:3].T@result[:3,:3],np.eye(3),atol=1e-6)
            or not math.isclose(float(np.linalg.det(result[:3,:3])),1.,abs_tol=1e-6)):
        raise ValueError('unknown_invalid_'+name)
    return result


def label_geometry(record,placement=None):
    pose=record.get('label_local_pose') or {}
    corners=np.asarray(pose.get('corners_local_xyz'),dtype=float)
    if corners.shape!=(4,3) or not np.isfinite(corners).all():raise ValueError('unknown_missing_exact_label_corners')
    normal=vector(pose.get('normal_local'),3,'label_normal')
    if not math.isclose(float(np.linalg.norm(normal)),1.,abs_tol=1e-6):raise ValueError('unknown_label_normal_not_unit')
    area=np.cross(corners[1]-corners[0],corners[2]-corners[0])
    if np.linalg.norm(area)<1e-9 or np.dot(area/np.linalg.norm(area),normal)<.999:
        raise ValueError('unknown_label_winding_or_degenerate_geometry')
    if abs(np.dot(corners[3]-corners[0],normal))>1e-6:raise ValueError('unknown_nonplanar_label')
    frame=record if placement is None else placement
    position=vector(frame.get('position_xyz',frame.get('center_xyz')),3,'nominal_label_owner_position')
    q=vector(frame.get('rotation_xyzw'),4,'nominal_label_owner_rotation')
    rotation=Rotation.from_quat(q).as_matrix()
    return {'entity_id':record['id'],'corners_world':corners@rotation.T+position,
        'normal_world':rotation@normal,'surface_prim_path':pose.get('surface_prim_path'),
        'pose_scope':'authored_or_commanded_placement_nominal_not_live_cargo_truth'}


class CameraModel:
    def __init__(self,calibration,*,provenance):
        if not isinstance(calibration,dict):raise ValueError('unknown_missing_camera_calibration')
        if calibration.get('head_link_name')!='torso_link':raise ValueError('unknown_not_G1_torso_camera')
        self.local=matrix(calibration.get('head_to_optical_matrix'),'head_to_optical')
        from .g1_camera import g1_tote_camera_mount
        fixed=g1_tote_camera_mount(np.eye(4))@np.diag([1.,-1.,-1.,1.])
        if not np.allclose(self.local[:3,:3],fixed[:3,:3],rtol=0.,atol=1e-7):
            raise ValueError('unknown_G1_fixed_camera_rotation_mismatch')
        self.width,self.height=calibration['width'],calibration['height'];self.K=copy.deepcopy(calibration['intrinsics'])
        values=[self.width,self.height,*(self.K[key] for key in ('fx','fy','cx','cy'))]
        if (any(type(v) not in (int,float) or not math.isfinite(v) for v in values)
                or min(self.width,self.height,self.K['fx'],self.K['fy'])<=0):
            raise ValueError('unknown_camera_intrinsics')
        self.kin=G1Kinematics();self.provenance=provenance
    @classmethod
    def from_actor(cls,actor):
        if not actor.get('camera_calibration'):raise ValueError('unknown_missing_camera_calibration')
        return cls(actor['camera_calibration'],provenance='delivered_actor_camera_calibration')
    def optical(self,actor,*,base=None):
        joints=dict(zip(actor['joint_names'],actor['joint_positions']))
        if base is None:
            odom=actor['odometry'];base=np.eye(4)
            base[:3,:3]=Rotation.from_quat(odom['quaternion_xyzw']).as_matrix();base[:3,3]=odom['position_xyz']
        return self.kin.torso_frame(joints,matrix(base,'measured_or_candidate_pelvis'))@self.local


def project(model,optical,label):
    optical=matrix(optical,'optical_pose');points=np.asarray(label['corners_world'],dtype=float);normal=vector(label['normal_world'],3,'label_normal')
    if (points.shape!=(4,3) or not np.isfinite(points).all()
            or not math.isclose(float(np.linalg.norm(normal)),1.,abs_tol=1e-6)):
        raise ValueError('unknown_invalid_label_geometry')
    center=points.mean(0);delta=center-optical[:3,3];distance=float(np.linalg.norm(delta))
    facing=float(np.dot(normal,-delta)/max(distance,1e-12));local=(points-optical[:3,3])@optical[:3,:3]
    reasons=[]
    if not .1<=distance<=2.:reasons.append('outside_range')
    if facing<math.cos(math.radians(60)):reasons.append('label_facing_away')
    if np.any(local[:,2]<=0):reasons.append('behind_camera');pixels=None;edge=0.;margin=-math.inf
    else:
        k=model.K;pixels=np.column_stack((k['fx']*local[:,0]/local[:,2]+k['cx'],k['fy']*local[:,1]/local[:,2]+k['cy']))
        margin=float(min(pixels[:,0].min(),model.width-pixels[:,0].max(),pixels[:,1].min(),model.height-pixels[:,1].max()))
        edge=float(np.linalg.norm(np.roll(pixels,-1,axis=0)-pixels,axis=1).min())
        if margin<3:reasons.append('outside_camera')
        if edge<12:reasons.append('insufficient_pixel_size')
    return {'projection_pass':not reasons,'reasons':reasons,'range_m':distance,'facing_cosine':facing,
      'minimum_pixel_edge':edge,'minimum_pixel_margin':margin,'pixels':pixels.tolist() if pixels is not None else None,
      'native_first_hit':'unknown_required_for_each_read','native_read_accepted':False}


class FootMap:
    def __init__(self,navigation,radius=.36):
        self.nav=normalize_navigation(navigation);self.radius=radius
        self.bounds=np.asarray(self.nav['bounds_xy'],dtype=float);obs=self.nav.get('obstacles',[])
        if (not math.isfinite(radius) or radius<=0 or self.bounds.shape!=(2,2)
                or not np.isfinite(self.bounds).all() or np.any(self.bounds[1]<=self.bounds[0])):
            raise ValueError('unknown_invalid_public_map_bounds_or_footprint')
        ids=[o['id'] for o in obs]
        if len(ids)!=len(set(ids)):raise ValueError('unknown_duplicate_public_obstacles')
        self.ids=ids;self.centers=np.asarray([o['center_xyz'][:2] for o in obs]).reshape(-1,2)
        self.halves=np.asarray([np.asarray(o['dimensions_xyz'][:2])/2 for o in obs]).reshape(-1,2)
        angles=np.asarray([math.radians(o['yaw_degrees']) for o in obs])
        if (not np.isfinite(self.centers).all() or not np.isfinite(self.halves).all()
                or np.any(self.halves<=0) or not np.isfinite(angles).all()):
            raise ValueError('unknown_invalid_public_obstacle_geometry')
        self.rot=np.asarray([[[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]] for a in angles]).reshape(-1,2,2)
    def free(self,xy):
        p=vector(xy,2,'foot_position')
        if np.any(p<self.bounds[0]+self.radius) or np.any(p>self.bounds[1]-self.radius):return False
        if not len(self.centers):return True
        local=np.einsum('ni,nij->nj',p-self.centers,self.rot)
        delta=np.maximum(np.abs(local)-self.halves,0)
        return bool(np.all(np.einsum('ni,ni->n',delta,delta)>self.radius**2))
    def route(self,start,goal):
        path=astar_path(start,goal,self.nav,radius=self.radius,resolution=.12)
        for a,b in itertools.pairwise(path):
            n=max(1,math.ceil(math.dist(a,b)/.03))
            if not all(self.free((1-t)*np.asarray(a)+t*np.asarray(b)) for t in np.linspace(0,1,n+1)):
                raise ValueError('unknown_route_fine_footprint_check_failed')
        return path


def inside_platform(xy,station,radius):
    yaw=station.get('yaw_rad',0.);delta=np.asarray(xy)-np.asarray(station['center_xyz'][:2])
    local=np.asarray([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])@delta
    return bool(np.all(np.abs(local)<=np.asarray(station['dimensions_xyz'][:2])/2-radius))


def enumerate_stations(model,actor,labels,footmap,station=None,*,floor_pelvis_z,heights=(0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.),maximum=24):
    """Propose views using real floor posture, or an explicitly present lift.

    A missing station means floor-only; no synthetic station observation or
    machine rate is created. The fixed camera still uses measured joint FK.
    """
    if not math.isfinite(floor_pelvis_z):raise ValueError('unknown_invalid_floor_pelvis_height')
    floor_only=station is None
    if floor_only:
        heights=(0.,)
    margin_values=[footmap.radius]
    for value in (() if floor_only else (station.get('dock_margin_m'),actor.get('elevation_stations',{}).get('shelf_lift',{}).get('docking_margin_m'))):
        if value is not None:
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError('unknown_invalid_native_docking_margin')
            margin_values.append(value)
    if not floor_only and len(margin_values)==1:raise ValueError('unknown_missing_native_docking_margin')
    docking_margin=None if floor_only else max(margin_values)
    points=np.asarray([np.asarray(label['corners_world']).mean(0) for label in labels]);center=points.mean(0)
    normals=np.asarray([label['normal_world'] for label in labels]);outward=normals.mean(0)[:2]
    if np.linalg.norm(outward)<1e-9:return []
    outward/=np.linalg.norm(outward);tangent=np.asarray([-outward[1],outward[0]])
    measured=Rotation.from_quat(actor['odometry']['quaternion_xyzw']).as_matrix()
    measured_yaw=math.atan2(measured[1,0],measured[0,0]);tilt=Rotation.from_euler('z',-measured_yaw).as_matrix()@measured
    result=[]
    for height,distance,lateral in itertools.product(heights,np.arange(.55,1.951,.1),[-.6,-.3,0.,.3,.6]):
        xy=center[:2]+distance*outward+lateral*tangent
        on_platform=False if floor_only else inside_platform(xy,station,footmap.radius)
        dock_zone=False if floor_only else inside_platform(xy,station,docking_margin)
        if not footmap.free(xy) or height and not dock_zone:continue
        if not floor_only and not station.get('lower_m',0)<=height<=station['upper_m']:continue
        support=station['center_xyz'][2]+station['dimensions_xyz'][2]/2+height if on_platform else 0.
        for yaw_offset in [-.1,0.,.1]:
            yaw=math.atan2(*(center[:2]-xy)[::-1])+yaw_offset
            base=np.eye(4);base[:3,:3]=Rotation.from_euler('z',yaw).as_matrix()@tilt
            base[:3,3]=[*xy,floor_pelvis_z+support]
            optical=model.optical(actor,base=base);measures=[project(model,optical,label) for label in labels]
            if not all(m['projection_pass'] for m in measures):continue
            margin=min(m['minimum_pixel_margin'] for m in measures)
            result.append({'xy':xy.tolist(),'yaw_rad':yaw,'elevation_m':height,'on_platform':on_platform,
                'support_mode':'floor' if floor_only else 'declared_platform_or_floor',
                'docking_margin_m':docking_margin,'nominal_docking_zone':dock_zone,
                'base_world_matrix':base.tolist(),'camera_optical_world':optical.tolist(),'measurements':measures,'margin':margin,
                'native_verified':False,'first_hit_status':'unknown','self_occlusion_status':'unknown_source_hull_check_required',
                'calibration_provenance':model.provenance})
    # Retain elevation diversity: native lowering time dominates upper-label TTL.
    bins={}
    for row in sorted(result,key=lambda x:(x['elevation_m'],-x['margin'])):
        key=row['elevation_m'];bins.setdefault(key,[])
        if len(bins[key])<4 and all(math.dist(row["xy"],other["xy"])>.15 for other in bins[key]):bins[key].append(row)
    return [r for values in bins.values() for r in values][:maximum]


def wrap(angle):return (angle+math.pi)%(2*math.pi)-math.pi


def plan_fresh_read_routes(rack_candidates,old_candidates,footmap,station=None,*,maximum_pairs=36):
    if type(maximum_pairs) is not int or not 1<=maximum_pairs<=36:
        raise ValueError('candidate_pair_limit_must_be_integer_1_through_36')
    floor_only=station is None
    if floor_only and any(row.get('elevation_m',0.)!=0. for row in [*rack_candidates,*old_candidates]):
        raise ValueError('unknown_elevated_candidate_without_native_station')
    lift_speed=None if floor_only else station.get('max_speed_m_s')
    if not floor_only and (type(lift_speed) not in (int,float) or not math.isfinite(lift_speed) or lift_speed<=0):
        raise ValueError('unknown_missing_native_elevation_rate')
    motion=g1_motion_contract()
    drive,turn,near_speed=(motion[k] for k in ('drive_speed','turn_speed','final_speed'))
    ranked=[];tested=0
    for rack,old in itertools.product(rack_candidates[:6],old_candidates[:6]):
        if tested>=maximum_pairs:break
        tested+=1
        # No elevated traversal outside the platform. Native lowering/raising is explicit.
        try:path=footmap.route(rack['xy'],old['xy'])
        except ValueError:continue
        length=sum(math.dist(a,b) for a,b in itertools.pairwise(path))
        heading=math.atan2(old['xy'][1]-rack['xy'][1],old['xy'][0]-rack['xy'][0])
        lift=0. if floor_only else rack['elevation_m']/lift_speed
        for order in ['rack_pair_then_old','old_then_rack_pair']:
            travel=heading if order.startswith('rack') else wrap(heading+math.pi)
            first_yaw,last_yaw=(rack['yaw_rad'],old['yaw_rad']) if order.startswith('rack') else (old['yaw_rad'],rack['yaw_rad'])
            tangent_turns=abs(wrap(travel-first_yaw))+abs(wrap(last_yaw-travel))
            # G1 AMO accepts native forward/lateral references. It may retain
            # the scan heading in ground transit; no wheeled tangent alignment.
            holonomic_turn=abs(wrap(last_yaw-first_yaw))
            optimistic=length/(math.sqrt(2)*drive)+lift+.5
            near=min(.5,length)
            reference_transit=(length-near)/drive+near/near_speed
            heuristic=reference_transit+holonomic_turn/turn+lift+5.
            read_steps=(['read_replacement','read_slot','navigate_floor_route','read_old_tote'] if order.startswith('rack')
                        else ['read_old_tote','navigate_floor_route','read_replacement','read_slot']) if floor_only else (
                        ['read_replacement','read_slot','native_lower_and_home','navigate_floor_route','read_old_tote'] if order.startswith('rack')
                        else ['read_old_tote','navigate_floor_route','native_raise_after_docking','read_replacement','read_slot'])
            ranked.append({'order':order,'rack_station':rack,'old_station':old,'floor_route':path if order.startswith('rack') else list(reversed(path)),
                'support_mode':'floor' if floor_only else 'declared_platform_or_floor',
                'requires_elevation_station':not floor_only,
                'native_elevation_transition_m':[] if floor_only else [rack['elevation_m'],0.] if order.startswith('rack') else [0.,rack['elevation_m']],
                'route_length_m':length,'optimistic_cap_bound_seconds':optimistic,'ranking_estimate_seconds':heuristic,
                'motion_reference':{'ground_speed_m_s':drive,'ground_turn_speed_rad_s':turn,'near_station_speed_m_s':near_speed,
                  'near_station_distance_m':near,'ground_mode':'holonomic_scan_heading_strafe_or_reverse',
                  'elevation_reference_m_s':lift_speed,'elevation_settling_time_s':'not_applicable_no_station' if floor_only else 'unknown_requires_native_actuator_settled_gate',
                  'G1_wheel_guides':'remain_open_not_required_for_biped_docking','native_validated':False},
                'comparison_estimates':{'prior_allground_0p25_tangent_turn_seconds':length/.25+tangent_turns/.3+lift+5.,
                  'source_unloaded_holonomic_seconds':heuristic},
                'freshness_status':'nominal_candidate_with_10s_prediction_reserve' if heuristic<=READ_TTL_S-10 else 'unknown_insufficient_TTL_prediction_reserve',
                'prediction_reserve_s':10.,'optimistic_command_reference_fits_TTL':optimistic<=READ_TTL_S,
                'ttl_verified':False,'native_first_hits_verified':False,'native_verified':False,
                'steps':['finish_replacement_placement_and_release','prepare_first_station_before_any_read',*read_steps,
                    'scan_exchange_with_three_fresh_native_receipts','confirm_native_scan_receipt',
                    *([] if floor_only else ['native_home_after_confirmation_if_elevated'])]})
    ranked.sort(key=lambda x:(not x['optimistic_command_reference_fits_TTL'],x['ranking_estimate_seconds']))
    return {'schema':SCHEMA,'status':'nominal_candidates' if ranked else 'unknown_no_bounded_candidate',
       'routes':ranked[:4],'candidate_pairs_examined':tested,'obstacle_ids_preserved':footmap.ids,
       'scope':'source geometry and encoder FK only; native rays, loaded-body stability and TTL remain unverified'}


class FreshReadLedger:
    """Track actual native public receipts; never turns projection into evidence."""
    def __init__(self,entities,placement_complete_time):
        if len(entities)!=3 or len(set(entities))!=3:raise ValueError('three distinct labels required')
        self.entities=tuple(entities);self.placement=float(placement_complete_time);self.reads={};self.used_evidence=set()
        if not math.isfinite(self.placement):raise ValueError('finite_placement_boundary_required')
    def observe(self,receipt):
        identity=receipt.get('entity_id')
        if identity not in self.entities:raise ValueError('unexpected_native_label_receipt')
        self.reads.pop(identity,None)
        if receipt.get('accepted') is not True:return False
        stamp=receipt.get('sim_time')
        if type(stamp) not in (int,float) or not math.isfinite(stamp) or stamp<self.placement:
            raise ValueError('native_read_must_follow_completed_placement')
        if not isinstance(receipt.get('evidence_id'),str) or not receipt['evidence_id']:raise ValueError('native_evidence_id_required')
        if receipt['evidence_id'] in self.used_evidence:raise ValueError('duplicate_native_evidence_id')
        self.used_evidence.add(receipt['evidence_id'])
        self.reads[identity]=copy.deepcopy(receipt);return True
    def before_scan(self,now):
        if type(now) not in (int,float) or not math.isfinite(now):raise ValueError('finite_native_clock_required')
        return all(entity in self.reads and 0<=now-self.reads[entity]['sim_time']<=READ_TTL_S for entity in self.entities)


class SourceSelfRays:
    """Read-only convex source hull intersections for a fixed measured posture.

    This is a conservative CPU self-occlusion diagnostic, never a PhysX first hit.
    Caller supplies correct source body FK; absent bodies remain unknown.
    """
    def __init__(self,colliders,frames_in_pelvis):
        from scipy.spatial import ConvexHull
        self.hulls=[];self.unknown=[]
        for collider in colliders:
            frame=frames_in_pelvis.get(collider['body'])
            if frame is None:self.unknown.append(collider['body']);continue
            points=np.asarray(collider['points_body_local'],dtype=float)
            try:
                vertices=(np.c_[points,np.ones(len(points))]@np.asarray(frame).T)[:,:3]
                planes=ConvexHull(vertices).equations
            except Exception:self.unknown.append(collider['path']);continue
            self.hulls.append((collider['path'],planes))
    def inspect(self,base,optical,label):
        inverse=np.linalg.inv(base)
        eye=(inverse@np.r_[optical[:3,3],1])[:3]
        endpoints=(np.c_[np.vstack([np.asarray(label['corners_world']).mean(0),label['corners_world']]),np.ones(5)]@inverse.T)[:,:3]
        blockers=[]
        for i,point in enumerate(endpoints):
            ray=point-eye;distance=float(np.linalg.norm(ray))
            for path,planes in self.hulls:
                initial=planes[:,:3]@eye+planes[:,3];slope=planes[:,:3]@ray
                parallel=np.abs(slope)<1e-12
                if np.any(parallel&(initial>1e-9)):continue
                lo=max(0.,float(np.max(-initial[slope< -1e-12]/slope[slope< -1e-12],initial=-math.inf)))
                hi=min(1.,float(np.min(-initial[slope>1e-12]/slope[slope>1e-12],initial=math.inf)))
                if lo<=hi and lo<1-.01/max(distance,1e-9):blockers.append({'ray':i,'collider':path,'fraction':lo})
        return {'status':'blocked' if blockers else 'unknown_incomplete_source_FK' if self.unknown else 'source_hulls_clear_not_native_first_hit',
                'blockers':blockers,'unresolved_source_bodies':self.unknown,'native_first_hit_verified':False}


def native_mjcf_body_frames(joints,source):
    """Source physical MJCF body FK, rooted at measured pelvis (no state writes)."""
    import xml.etree.ElementTree as ET
    result={};unknown=[]
    model=ET.parse(source).getroot()
    pelvis=next(body for body in model.findall('worldbody/body') if body.get('name')=='pelvis')
    def visit(body,parent,is_root=False):
        frame=parent.copy()
        if not is_root:
            local=np.eye(4);local[:3,3]=np.fromstring(body.get('pos','0 0 0'),sep=' ')
            wxyz=np.fromstring(body.get('quat','1 0 0 0'),sep=' ')
            local[:3,:3]=Rotation.from_quat([*wxyz[1:],wxyz[0]]).as_matrix();frame=frame@local
            for joint in body.findall('joint'):
                name=joint.get('name')
                if name not in joints:unknown.append(name);return
                axis=np.fromstring(joint.get('axis','0 0 1'),sep=' ');axis/=np.linalg.norm(axis)
                anchor=np.fromstring(joint.get('pos','0 0 0'),sep=' ')
                rotate=Rotation.from_rotvec(axis*joints[name]).as_matrix()
                move=np.eye(4);move[:3,:3]=rotate;move[:3,3]=anchor-rotate@anchor;frame=frame@move
        result[body.get('name')]=frame
        for child in body.findall('body'):visit(child,frame)
    visit(pelvis,np.eye(4),True)
    return result,unknown


def g1_motion_contract():
    """Read the same frozen source settings acknowledged by the G1 backend."""
    import sys
    source=str(BENCHMARK/'src')
    if source not in sys.path:sys.path.insert(0,source)
    from logistics_benchmark.runtime.session.settings import Settings
    motion=Settings.load(BENCHMARK/'configs/simulation.toml').motion
    return {name:float(getattr(motion,name)) for name in
        ('drive_speed','turn_speed','final_speed','robot_radius','route_clearance_margin')}


def plan_exchange_reads(actor,public,goal,*,placement_complete_time,maximum_pairs=36):
    """Plan BOTH post-placement read orders, with no simulator state writes.

    A candidate is not an execution certificate. The caller must navigate via
    native commands, obey docking/support interlocks, refresh actual encoders,
    and obtain three live native read receipts before scan/confirmation. Missing
    delivered optics or exact compiler label corners remains an explicit unknown.
    """
    try:
        actor=actor.get('robot_observable',actor)
        if (type(placement_complete_time) not in (int,float) or not math.isfinite(placement_complete_time)
                or not placement_complete_time<=float(actor['sim_time'])):
            raise ValueError('unknown_invalid_post_placement_boundary')
        model=CameraModel.from_actor(actor)
        workcell=public['workcell'];navigation=workcell['navigation']
        if not navigation.get('obstacles'):raise ValueError('unknown_missing_public_obstacle_map')
        source=g1_motion_contract();footmap=FootMap(navigation,radius=source['robot_radius']+source['route_clearance_margin'])
        station=workcell.get('elevation_stations',{}).get('shelf_lift')
        measured_station=actor.get('elevation_stations',{}).get('shelf_lift')
        if (station is None)!=(measured_station is None):
            raise ValueError('unknown_inconsistent_native_elevation_station_channels')
        support=0.
        if station is not None:
            height=float(measured_station['position_m'])
            if not math.isfinite(height):raise ValueError('unknown_invalid_native_elevation_height')
            support=(station['center_xyz'][2]+station['dimensions_xyz'][2]/2+height
                if measured_station.get('deck_contact') is True else 0.)
            if height>.03 and measured_station.get('deck_contact') is not True:
                raise ValueError('unknown_elevated_support_not_measured')
        floor_pelvis_z=float(vector(actor['odometry']['position_xyz'],3,'actual_pelvis_position')[2])-support
        bins={row['id']:row for row in workcell['nominal_totes']}
        slot=workcell['regions'][goal['slot_id']];destination=workcell['regions'][goal['destination_id']]
        replacement=goal['spare_bin_ids'][0]
        labels=[label_geometry(bins[replacement],slot),label_geometry({'id':goal['slot_id'],**slot})]
        old=label_geometry(bins[goal['old_bin_id']],destination)
        rack=enumerate_stations(model,actor,labels,footmap,station,floor_pelvis_z=floor_pelvis_z)
        old_candidates=enumerate_stations(model,actor,[old],footmap,station,floor_pelvis_z=floor_pelvis_z,heights=(0.,))
        result=plan_fresh_read_routes(rack,old_candidates,footmap,station,maximum_pairs=maximum_pairs)
        result.update(placement_complete_time=float(placement_complete_time),source_motion_contract=source,
            support_mode='floor' if station is None else 'declared_platform_or_floor',
            native_floor_pelvis_height_m=floor_pelvis_z,
            elevation_station_observation_required=station is not None,
            required_native_read_entities=[replacement,goal['slot_id'],goal['old_bin_id']],
            calibration_provenance=model.provenance,actual_obstacle_count=len(footmap.ids),
            execution_readiness='requires_native_first_hits_and_actual_receipt_TTL',
            source_self_occlusion='unknown_requires_native_first_hit_or_separate_source_hull_check')
        return result
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        return {'schema':SCHEMA,'status':'unknown','reason':str(exc),
            'native_verified':False,'ttl_verified':False,'native_first_hits_verified':False}
