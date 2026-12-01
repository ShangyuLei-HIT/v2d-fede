"""Native navigation adapters; routing uses FEDE's existing guarded map helper.

Feedback/budget/arrival flow follows ASPIRE behavior/adapter.py at
fa00f0ef2bc1d91d594b9aa502c22133c9f538f7 (Apache-2.0). TIAGO commands use
its source differential wheel geometry; G1 keeps its native balance controller.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np


def tote_navigation(backend):
    """Bind the materialized scene map and its measured collision envelope."""
    root = backend.scene
    description = json.loads((root / "navigation.json").read_text())
    with np.load(root / description.get("map", "map.npz"), allow_pickle=False) as data:
        occupied, transform = np.asarray(data["occupancy"], dtype=bool), np.asarray(data["T_map_px"], dtype=float)
    resolution = float(np.linalg.norm(transform[:2, 0]))
    envelope = description.get("robot_collision_envelope") or {}
    radius = envelope.get("circumscribed_radius_m")
    if not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0:
        raise ValueError("native navigation requires the measured robot collision envelope")
    nav = SimpleNamespace(occupied=occupied, T_map_px=transform, resolution=resolution)
    motion = SimpleNamespace(robot_radius=float(radius), route_clearance_margin=resolution)
    return nav, SimpleNamespace(motion=motion)


def _wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def refresh_tote_radius(skills):
    """Measure the current full robot/cargo footprint after physical arm moves.

    The authored initial spread-arm radius cannot certify a later folded pose.
    Reuse the enabled source shapes and actual rigid-body readback, retaining
    every robot collider. This changes no obstacle or collision guard.
    """
    from .source_collision_geometry import place_record
    from .logistics_planning_scene import native_body_poses,scene_geometry
    native = skills.native
    roots = {identity:item['prim_path'] for identity,item in native.manifest['objects'].items()}
    shapes = scene_geometry(skills,native.backend.stage,roots)['records']
    states = native.evaluation_state().get('objects',{})
    held = {identity for identity,state in states.items() if state.get('held_by') or state.get('hand_contacts',[])}
    direct_contact=sorted(held)
    from .logistics_carry import contained_members
    contained=contained_members(dict.fromkeys(held,()),states,skills.owner._knowledge.get('native_manifest',{}),
                                skills.owner._knowledge.get('task',{}))
    held.update(contained)
    records = [row for row in shapes if row['role']=='robot' or row.get('canonical_entity_id') in held]
    if not records:
        raise ValueError('native navigation has no measured robot collision geometry')
    poses = native_body_poses(skills,[row['rigid_body_path'] for row in records if row['rigid_body_path']])
    center = skills._base()[:2,3]
    radius = max(float(np.linalg.norm(place_record(row,poses)['vertices'][:,:2]-center,axis=1).max()) for row in records)
    if not math.isfinite(radius) or radius<=0:
        raise ValueError('invalid measured native collision footprint')
    native.settings.motion.robot_radius = radius
    return {'source':'enabled_source_colliders_at_actual_PhysX_body_poses','radius_m':radius,
            'robot_collider_count':sum(row['role']=='robot' for row in records),'held_object_ids':sorted(held),
            'direct_contact_ids':direct_contact,'contained_goods':contained,
            'grasp_verified':False,'scope':'current measured posture; native collision guards remain authoritative'}


def tiago_navigation_wheels(profile, heading, distance, *, final, yaw_tolerance):
    """Copy TiagoPhasePolicy's native navigate wheel law, without replanning.

    Source: tiago_exchange_policy.py navigate branch. Its minimum differential
    overcomes the four cylindrical wheels' skid resistance. These are source
    wheel motor references, not a requested ideal base yaw rate. Source drive
    limits/gains/friction and the native map/contact guards remain unchanged.
    """
    turn = math.copysign(min(5., 3.7 + 2.5 * abs(heading)), heading) if abs(heading) > yaw_tolerance else 0.
    radius = profile['base']['wheel_radius_m']
    speed = (0. if final or abs(heading) > .12 else min(2., .15 / radius, distance * 10.))
    return {name:float(np.clip(speed + (-turn if 'left' in name else turn),
                              *profile['joints'][name]['control_limits']))
            for name in profile['joint_groups']['wheels']}


def sorting_tiago_odometry(skills):
    """The existing turn controller's actor view, from actual robot readback."""
    native = skills.native
    position, quaternion = native.pelvis.get_world_pose()
    names = list(native.articulation.dof_names)
    return {'sim_time':native.time,'joint_names':names,
        'joint_positions':np.asarray(native.articulation.get_joint_positions()).tolist(),
        'odometry':{'position_xyz':np.asarray(position).tolist(),
            'quaternion_xyzw':np.roll(np.asarray(quaternion),-1).tolist(),
            'linear_velocity':np.asarray(native.pelvis.get_linear_velocity()).tolist(),
            'angular_velocity':np.asarray(native.pelvis.get_angular_velocity()).tolist(),
            'sensor_model':'ideal_native_robot_odometry'}}


def tiago_goal_parking(profile, goal, nav, free, radius, *, quantum, dt, timeout_s, tolerance_m, tolerance_rad):
    """Adapt only source precision_park's entry guard to the native sorting map.

    The original phase's wheel law, PI, finite strokes and settling checks are
    inherited unchanged. Its fixed loaded-tote footprint is replaced by the
    sorting task's original map guard, also checked before every native action.
    """
    from .tiago_exchange_policy import TiagoPhasePolicy
    from logistics_benchmark.runtime.helpers.navigation import pixel,cell_free,line_free
    class NativeMapTiagoParking(TiagoPhasePolicy):
        def _enter(self, actor, joints, base, public_goal):
            phase = self.phases[self.phase_index]
            target = np.asarray(phase['xy'],dtype=float)
            direction = np.asarray([math.cos(phase['yaw']),math.sin(phase['yaw'])])
            before = target - direction * phase['parking_stroke_m']
            if (np.linalg.norm(base[:2,3]-target) > .35
                    or not all(cell_free(free,pixel(nav,p)) for p in (base[:2,3],before,target))
                    or not line_free(pixel(nav,before),pixel(nav,target),free)):
                raise ValueError('precision parking requires a nearby clear native-map stroke')
            # Source precision_park entry state; no native state is assigned.
            self.state = {'start_step':self.control_step,'terminal_start':len(actor.get('terminal_results',[])),
                'target':target,'direction':direction,'normal':np.asarray([-direction[1],direction[0]]),
                'mode':'reverse','cycles':0,'start_position_xy':base[:2,3].copy(),'settling_since':None}
            self.turn_trim = 0.
            self._trace('native_map_precision_parking_planned',target_xy=target.tolist(),
                footprint_radius_m=radius,source='existing_TiagoPhasePolicy_precision_park')
    phase = {'op':'precision_park','name':'api_native_final_pose','xy':list(goal[:2]),'yaw':goal[2],
        'timeout_s':timeout_s,'yaw_tolerance_rad':tolerance_rad,'parking_stroke_m':.30,
        'position_bounds_xy_m':[min(.01,tolerance_m/math.sqrt(2.))]*2,'carry_radius_m':radius}
    return NativeMapTiagoParking(profile, {'physics_hz':1./quantum,'hold_ticks':round(dt/quantum)}, [phase])


def drive(skills, plan, goal, *, tolerance_m, tolerance_rad, max_steps, _position_only=False):
    """Follow an A* route using fresh base readback, then verify final yaw."""
    from logistics_benchmark.runtime.helpers.navigation import line_free, pixel, free_space, cell_free
    native, owner = skills.native, skills.owner
    profile = owner._knowledge["robot_profile"]
    robot = profile["id"]
    if robot == 'pal_tiago_dual' and hasattr(owner,'pump'):
        return drive_tiago_tote(skills,plan,goal,tolerance_m=tolerance_m,
                                tolerance_rad=tolerance_rad,max_steps=max_steps)
    if robot == 'pal_tiago_dual' and not _position_only:
        return drive_tiago_sorting(skills,plan,goal,tolerance_m=tolerance_m,
                                   tolerance_rad=tolerance_rad,max_steps=max_steps)
    quantum = owner._knowledge["action_contract"]["duration"]["quantum_seconds"]
    dt = quantum * max(1, round(.04 / quantum))
    paths = [np.asarray(p, dtype=float) for p in plan["route_waypoints_xy"]]
    if paths:
        paths[-1] = np.asarray(goal[:2], dtype=float)
    index, stalled, steps, commands = 0, 0, 0, 0
    previous = np.asarray(skills.get_base_pose())
    progress_pose = previous.copy()
    nav = native.navigation
    free = free_space(nav, native.settings.motion.robot_radius)
    is_tote = hasattr(owner, "pump")

    def command(forward, yaw_rate, wheel_targets=None):
        nonlocal commands
        if wheel_targets is not None:
            owner.command({'seconds':dt,'joint_velocities':wheel_targets})
            commands += 1
            return
        if robot == "g1_dex3" or not is_tote:
            owner.command({"seconds": dt, "base_velocity": [forward, 0., yaw_rate]})
            commands += 1
            return
        radius, track = profile["base"]["wheel_radius_m"], profile["base"]["wheel_track_m"]
        values = {name: (forward + (yaw_rate * track / 2 if "right" in name else -yaw_rate * track / 2)) / radius
                  for name in profile["joint_groups"]["wheels"]}
        owner.command({"seconds": dt, "joint_velocities": values})
        commands += 1

    status = "step_limit"
    try:
        for steps in range(max_steps):
            measured = np.asarray(skills.get_base_pose())
            distance = float(np.linalg.norm(measured[:2] - goal[:2]))
            yaw_error = _wrap(goal[2] - measured[2])
            if distance <= tolerance_m and (_position_only or abs(yaw_error) <= tolerance_rad):
                status = "arrived"
                break
            while index < len(paths) - 1 and np.linalg.norm(measured[:2] - paths[index]) <= max(tolerance_m, nav.resolution):
                index += 1
            target = paths[index] if index < len(paths) else np.asarray(goal[:2])
            if (not cell_free(free, pixel(nav, measured[:2])) or not cell_free(free, pixel(nav, target))
                    or not line_free(pixel(nav, measured[:2]), pixel(nav, target), free)):
                status = "route_departure"
                break
            delta = target - measured[:2]
            heading = _wrap(math.atan2(delta[1], delta[0]) - measured[2]) if distance > tolerance_m else yaw_error
            forward = min(.15, float(np.linalg.norm(delta)) * .8) if distance > tolerance_m and abs(heading) < .25 else 0.
            yaw_rate = float(np.clip(heading * 1.2, -.35, .35))
            wheels = (tiago_navigation_wheels(profile, heading, float(np.linalg.norm(delta)),
                final=distance <= tolerance_m,yaw_tolerance=tolerance_rad)
                if robot == 'pal_tiago_dual' and not is_tote else None)
            command(forward,yaw_rate,wheels)
            if np.linalg.norm(measured[:2] - progress_pose[:2]) > .003 or abs(_wrap(measured[2] - progress_pose[2])) > .01:
                stalled, progress_pose = 0, measured.copy()
            else:
                stalled += 1
            if stalled * dt >= 4.:
                status = "stalled"
                break
            previous = measured
        command(0., 0.)
    except BaseException:
        # Preserve the native termination/budget exception, including if its
        # guard refuses a subsequent zero-velocity command.
        try: command(0., 0.)
        except Exception: pass
        raise
    actual = skills.get_base_pose()
    error = math.hypot(actual[0] - goal[0], actual[1] - goal[1])
    angle = abs(_wrap(actual[2] - goal[2]))
    arrived = error <= tolerance_m and (_position_only or angle <= tolerance_rad)
    if not arrived and status == 'arrived':
        status = 'arrival_tolerance'
    return {"ok": arrived, "status": "arrived" if arrived else status, "steps_executed": commands,
            "position_error_m": error, "yaw_error_rad": angle, "base_pose": actual,
            "plan": plan, "task_success": None}


def drive_tiago_sorting(skills,plan,goal,*,tolerance_m,tolerance_rad,max_steps):
    """Existing map routing to a clear stroke, then source precision parking."""
    from logistics_benchmark.runtime.helpers.navigation import free_space,pixel,cell_free,line_free,route
    native,owner = skills.native,skills.owner
    nav = native.navigation
    radius = native.settings.motion.robot_radius
    free = free_space(nav,radius)
    direction = np.asarray([math.cos(goal[2]),math.sin(goal[2])])
    staging = np.asarray(goal[:2])-direction*.30
    current = skills.get_base_pose()
    quantum = owner._knowledge['action_contract']['duration']['quantum_seconds']
    ticks = max(1,round(.04/quantum))
    dt = ticks*quantum
    zero = {'seconds':dt,'joint_velocities':dict.fromkeys(owner._knowledge['robot_profile']['joint_groups']['wheels'],0.)}
    if (cell_free(free,pixel(nav,goal[:2]))
            and math.hypot(current[0]-goal[0],current[1]-goal[1]) <= tolerance_m
            and abs(_wrap(current[2]-goal[2])) <= tolerance_rad):
        owner.command(zero)
        actual = skills.get_base_pose()
        distance = math.hypot(actual[0]-goal[0],actual[1]-goal[1])
        angle = abs(_wrap(actual[2]-goal[2]))
        arrived = distance <= tolerance_m and angle <= tolerance_rad
        return {'ok':arrived,'status':'arrived' if arrived else 'arrival_tolerance',
            'steps_executed':1,'position_error_m':distance,'yaw_error_rad':angle,
            'base_pose':actual,'plan':plan,'task_success':None,
            'controller':'native_wheel_stop_at_measured_goal'}
    paths = route(nav,current[:2],staging,radius,native.settings.motion.route_clearance_margin)
    if (paths is None or not cell_free(free,pixel(nav,goal[:2]))
            or not line_free(pixel(nav,staging),pixel(nav,goal[:2]),free)):
        return {'ok':False,'status':'pose_approach_blocked','steps_executed':0,
            'position_error_m':math.hypot(current[0]-goal[0],current[1]-goal[1]),
            'yaw_error_rad':abs(_wrap(current[2]-goal[2])),'base_pose':current,'plan':plan,'task_success':None}
    # Validate the source phase's bounds before any staging action. Its state
    # is initialized later from fresh parking-entry readback, never this pose.
    policy = tiago_goal_parking(owner._knowledge['robot_profile'],goal,nav,free,radius,
        quantum=quantum,dt=dt,timeout_s=max_steps*dt,
        tolerance_m=tolerance_m,tolerance_rad=tolerance_rad)
    staging_plan = {**plan,'route_waypoints_xy':[np.asarray(p).tolist() for p in paths],
        'pose_approach_xy':staging.tolist(),'pose_goal':list(goal)}
    approach = drive(skills,staging_plan,[*staging,goal[2]],tolerance_m=.035,
        tolerance_rad=tolerance_rad,max_steps=max_steps,_position_only=True)
    count = approach['steps_executed']
    reason = approach['status'] if not approach['ok'] else 'step_limit'
    cycles = 0
    if approach['ok'] and count < max_steps:
        policy.phases[0]['timeout_s'] = (max_steps-count)*dt
        try:
            for _ in range(max_steps-count):
                actual = skills.get_base_pose()
                if (not cell_free(free,pixel(nav,actual[:2]))
                        or not line_free(pixel(nav,actual[:2]),pixel(nav,staging),free)
                        or not line_free(pixel(nav,actual[:2]),pixel(nav,goal[:2]),free)):
                    reason = 'route_departure'
                    break
                generated = policy(sorting_tiago_odometry(skills),{})
                if policy.state is not None:
                    cycles = max(cycles,policy.state.get('cycles',0))
                if generated is None:
                    reason = policy.failure_reason or policy.status
                    break
                # The source parking phase owns wheels only. Preserve all
                # existing arm/torso/gripper motor references.
                owner.command({'seconds':dt,'joint_velocities':generated['joint_velocities']})
                count += 1
                if policy.status in {'failed','complete'}:
                    reason = policy.failure_reason or policy.status
                    break
            owner.command(zero)
            count += 1
        except BaseException:
            try: owner.command(zero)
            except Exception: pass
            raise
    actual = skills.get_base_pose()
    distance = math.hypot(actual[0]-goal[0],actual[1]-goal[1])
    angle = abs(_wrap(actual[2]-goal[2]))
    arrived = policy.status == 'complete' and distance <= tolerance_m and angle <= tolerance_rad
    return {'ok':arrived,'status':'arrived' if arrived else 'arrival_tolerance' if reason=='complete' else reason,
        'position_error_m':distance,'yaw_error_rad':angle,'base_pose':actual,'steps_executed':count,
        'controller':'existing_TiagoPhasePolicy_precision_park','approach':approach,
        'parking_cycles':cycles,'parking_status':policy.status,
        'plan':plan,'task_success':None}


def drive_tiago_tote(skills, plan, goal, *, tolerance_m, tolerance_rad, max_steps):
    """Reuse the existing four-wheel TIAGO phase controller and its feedback.

    Its skid-turn effort, wheel limits, measured heading, and forward alignment
    are already part of the native tote controller. No R1 holonomic constants
    or artificial yaw/pose updates are introduced by this API adapter.
    """
    from .tiago_exchange_policy import TiagoPhasePolicy
    from logistics_benchmark.runtime.helpers.navigation import free_space, pixel, cell_free
    native, owner = skills.native, skills.owner
    quantum = owner._knowledge['action_contract']['duration']['quantum_seconds']
    ticks = max(1,round(.04/quantum))
    layout = json.loads((native.backend.scene / 'navigation.json').read_text())
    layout.update(physics_hz=1./quantum,hold_ticks=ticks)
    phase = {'op':'navigate','name':'api_native_goal','xy':list(goal[:2]),'yaw':goal[2],
        'timeout_s':max_steps*ticks*quantum,'position_tolerance_m':tolerance_m,
        'yaw_tolerance_rad':tolerance_rad,'carry_radius_m':plan['robot_radius_m'],
        'grid_resolution_m':native.navigation.resolution,
        'max_forward_wheel_rad_s':min(2.,.15/owner._knowledge['robot_profile']['base']['wheel_radius_m'])}
    policy = TiagoPhasePolicy(owner._knowledge['robot_profile'],layout,[phase])
    free = free_space(native.navigation,plan['robot_radius_m'])
    commands,reason = 0,'step_limit'
    zero = {'seconds':ticks*quantum,'joint_velocities':dict.fromkeys(
        owner._knowledge['robot_profile']['joint_groups']['wheels'],0.)}
    try:
        for _ in range(max_steps):
            measured = skills.get_base_pose()
            if not cell_free(free,pixel(native.navigation,measured[:2])):
                reason='route_departure'
                break
            command = policy(owner.observe()['robot_observable'],owner.get_task_context())
            if command is None:
                reason=policy.failure_reason or policy.status
                break
            owner.command(command)
            commands+=1
            if policy.status in {'complete','failed'}:
                reason=policy.failure_reason or policy.status
                break
        owner.command(zero)
        commands+=1
    except BaseException:
        try: owner.command(zero)
        except Exception: pass
        raise
    actual=skills.get_base_pose()
    distance=float(np.linalg.norm(np.asarray(actual[:2])-goal[:2]))
    angle=abs(_wrap(actual[2]-goal[2]))
    arrived=distance<=tolerance_m and angle<=tolerance_rad
    return {'ok':arrived,'status':'arrived' if arrived else reason,'position_error_m':distance,
        'yaw_error_rad':angle,'base_pose':actual,'steps_executed':commands,'plan':plan,
        'controller':'existing_TiagoPhasePolicy','task_success':None}
