"""Explicit Test-only G1 native retreat/rest/redock protocol v2.

Existing native navigation and manipulation collision/motor laws remain the
executors. No pose is assigned by this controller. Adoption needs a fresh root.
"""
from __future__ import annotations
import copy
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .g1_exchange_policy import G1ExchangeController

PROTOCOL = 'loaded_tote_tools_clearance_v2'
SCHEMA = 'fede.native_controller.clearance_rest_sequence_request.v2'


class G1ClearanceRestController(G1ExchangeController):
    def __init__(self, public):
        super().__init__(public, native_rest_preparation=True, loaded_pickup_only=True)
        self.rest_preparation_protocol = PROTOCOL
        self.clearance = None

    def _clearance_fail(self, reason):
        self.report['rest_preparation_request'].update(status='failed', requires_action=False)
        return self._fail(reason, phase=self.phase)

    def _request_pick_rest(self, now, identity):
        super()._request_pick_rest(now, identity)
        from .g1_scan_plan import FootMap
        actor = self.latest_delivered['robot_observable']
        base = self._base(actor)
        yaw = math.atan2(base[1, 0], base[0, 0])
        envelope = self._envelope(self.latest_delivered)
        envelope.bind(self.latest_delivered)
        radius = envelope.radius(actor)
        footmap = FootMap(envelope.navigation, radius=radius)
        attempts, selected = [], None
        # Finite source-map queries, no native action until a legal corridor
        # endpoint and its original full-source straight sweep both pass.
        for distance in (.30, .45, .60):
            xy = base[:2, 3] - np.asarray([math.cos(yaw), math.sin(yaw)]) * distance
            row = {'distance_m': distance, 'xy': xy.tolist(), 'source_map_free': footmap.free(xy)}
            attempts.append(row)
            if not row['source_map_free']:
                continue
            try:
                envelope.straight(actor, xy, yaw)
            except ValueError as exc:
                row['source_sweep_refusal'] = str(exc)
                continue
            row['source_sweep_clear'] = True
            selected = [*xy.tolist(), yaw]
            break
        nominal = {side: list(values.values()) for side, values in self._pick_rest['targets'].items()}
        request = self.report['rest_preparation_request']
        request.update(schema=SCHEMA, protocol=PROTOCOL, requires_action=False,
            status='native_retreat_pending', nominal_rest_joint_goals=nominal,
            maximum_total_sim_seconds=60., host_deadline_sim_time_s=now + 60.,
            action={'method': 'move_synchronized_sequence', 'tolerance_rad': .01,
                'maximum_total_steps': 400, 'maximum_sim_seconds': 16.,
                'requested_dt_s': .04, 'strategy': {'trajectory_planner': 'curobo'}},
            navigation={'executor': 'existing_NativeNavigator_straight_SourceEnvelope',
                'maximum_each_sim_seconds': 20., 'arrival_xy_m': .04,
                'arrival_yaw_rad': .08, 'stopped_xy_m_s': .025, 'stable_seconds': .5,
                'native_pose_write': False},
            previous_v1_windows_unchanged={'steps': 300, 'arm_sim_seconds': 14., 'host_sim_seconds': 15.},
            v2_window_scope='explicit_new_protocol_only; root/task/native predicates and budgets unchanged',
            dock_pose_actual_xy_yaw=[*base[:2, 3].tolist(), yaw],
            retreat_pose_xy_yaw=selected, retreat_source_candidates=attempts,
            retreat_source_radius_m=radius,
            goal_source='nominal_Settings_rest_plus_explicit_geometry_directed_stages',
            preparation_offset_rad={'right_shoulder_pitch_joint': -.05},
            fresh_scene_capture_each_arm_stage=True, native_grasp_verified=False)
        self.report['pick_rest_preparation'].update(maximum_sim_seconds=60., protocol=PROTOCOL)
        self.clearance = {'dock_pose': request['dock_pose_actual_xy_yaw'], 'retreat_pose': selected,
            'phase_started': now, 'redock_complete': False}
        if selected is None:
            return self._clearance_fail('no_source_map_and_full_geometry_clear_retreat_endpoint')
        self.phase, self.navigator = 'clearance_retreat_v2', None
        return self._idle()

    def _publish_clearance_stages(self, actor, now):
        measured = dict(zip(actor['joint_names'], actor['joint_positions']))
        nominal = self._pick_rest['targets']
        first = {side: {name: measured[name] for name in arm} for side, arm in nominal.items()}
        for side in first:
            first[side][side + '_shoulder_pitch_joint'] = .2 if side == 'left' else .07
            first[side][side + '_elbow_joint'] = nominal[side][side + '_elbow_joint']
        second = copy.deepcopy(nominal)
        second['right']['right_shoulder_pitch_joint'] = .07
        final = copy.deepcopy(nominal)
        final['right']['right_shoulder_pitch_joint'] = .15
        stages = []
        for index, (name, target) in enumerate(zip(
                ['pitch_elbow_in_clearance', 'adduct_in_clearance', 'final_right_pitch'],
                [first, second, final])):
            stages.append({'stage_index': index, 'stage_id': name,
                'joint_names': {side: list(arm) for side, arm in target.items()},
                'joint_goals': {side: list(arm.values()) for side, arm in target.items()}})
        self.clearance.update(arm_started=now, final_targets=final)
        self.report['rest_preparation_request'].update(status='arm_sequence_requested', requires_action=True,
            arm_stages=stages, arm_request_time_s=now, redock_and_host_reserve_sim_seconds=20.5,
            stage1_nonmoving_joint_provenance='fresh_actual_retreat_endpoint_joint_readback',
            joint_goals=stages[-1]['joint_goals'], joint_names=stages[-1]['joint_names'])
        self.phase = 'clearance_arms_v2'

    def _run(self, delivered, public):
        if not self.phase.startswith('clearance_'):
            return super()._run(delivered, public)
        self.latest_delivered = delivered
        actor, world = delivered['robot_observable'], delivered['world_fact']
        now = float(actor['sim_time'])
        if self.report['status'] != 'running':
            return None
        if world.get('physics_valid') is not True or world.get('robot_fallen') is not False:
            return self._clearance_fail('native_robot_fall_or_invalid_physics')
        if now - self._pick_rest['requested_time'] > 60.:
            return self._clearance_fail('clearance_rest_v2_total_window_expired')
        if self.phase in {'clearance_retreat_v2', 'clearance_redock_v2'}:
            if now - self.clearance['phase_started'] > 20.:
                return self._clearance_fail('clearance_rest_v2_navigation_window_expired')
            retreat = self.phase == 'clearance_retreat_v2'
            target = self.clearance['retreat_pose' if retreat else 'dock_pose']
            command, reached = self._navigate(actor, world, delivered, target[:2], target[2], straight=True)
            if reached:
                self.navigator = None
                if retreat:
                    self._publish_clearance_stages(actor, now)
                else:
                    self.clearance['redock_complete'] = True
                    self._pick_rest.update(stable_since=None, samples=[])
                    self.phase = 'clearance_verify_v2'
                    self.report['rest_preparation_request'].update(status='fresh_host_verification', requires_action=False)
                return self._idle()
            return command
        if self.phase == 'clearance_arms_v2':
            if now - self.clearance['arm_started'] > 16.:
                return self._clearance_fail('clearance_rest_v2_arm_window_expired')
            desired = {name: value for arm in self.clearance['final_targets'].values() for name, value in arm.items()}
            measured = dict(zip(actor['joint_names'], actor['joint_positions']))
            velocity = dict(zip(actor['joint_names'], actor['joint_velocities']))
            if (max(abs(measured[name] - value) for name, value in desired.items()) <= .01
                    and max(abs(velocity[name]) for name in desired) <= .10):
                self.report['rest_preparation_request'].update(status='native_redock_pending', requires_action=False)
                self.phase, self.navigator = 'clearance_redock_v2', None
                self.clearance['phase_started'] = now
            return self._idle()
        if self.phase == 'clearance_verify_v2':
            return self._finish_clearance_rest_v2(actor, world, now)
        return self._clearance_fail('unknown_clearance_rest_v2_phase')

    def _finish_clearance_rest_v2(self, actor, world, now):
        if not self.clearance['redock_complete']:
            return self._clearance_fail('fresh_host_verification_before_actual_redock')
        base = self._base(actor)
        dock = self.clearance['dock_pose']
        yaw = math.atan2(base[1, 0], base[0, 0])
        yaw_error = (yaw - dock[2] + math.pi) % (2 * math.pi) - math.pi
        if math.dist(base[:2, 3], dock[:2]) >= .04 or abs(yaw_error) >= .08:
            return self._clearance_fail('actual_redock_pose_left_original_arrival_envelope')
        request = self._pick_rest
        if now <= request["requested_time"]:
            return self._idle()
        if now - request["requested_time"] > 60.:
            self.report["rest_preparation_request"].update(status="protocol_request_unfulfilled", requires_action=False)
            return self._fail("protocol_request_unfulfilled", phase=self.phase)
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        velocity = dict(zip(actor["joint_names"], actor["joint_velocities"]))
        desired = {name: value for arm in request["targets"].values() for name, value in arm.items()}
        odometry = actor["odometry"]
        speed = odometry.get("pose_window_velocity_xyz")
        ready = (odometry.get("pose_window_ready") is True and speed is not None
            and np.isfinite(speed).all() and math.hypot(*speed[:2]) <= .025
            and max(abs(measured[name] - value) for name, value in desired.items()) <= .10
            and max(abs(velocity[name]) for name in desired) <= .10)
        base = self._base(actor)
        roll, pitch, _ = Rotation.from_matrix(base[:3, :3]).as_euler("xyz")
        sample = np.asarray([base[2, 3], roll, pitch, measured["waist_yaw_joint"],
                             measured["waist_roll_joint"], measured["waist_pitch_joint"]])
        if not ready or not np.isfinite(sample).all():
            request["stable_since"], request["samples"] = None, []
            return self._idle()
        request["samples"].append(sample.tolist())
        if np.any(np.ptp(np.asarray(request["samples"]), axis=0)
                  > np.asarray([.005, .02, .02, .02, .02, .02])):
            request["stable_since"], request["samples"] = now, [sample.tolist()]
            return self._idle()
        if request["stable_since"] is None:
            request["stable_since"] = now
        if now - request["stable_since"] < .5:
            return self._idle()
        # Fresh host observation, actual target and actual torso. No recorded
        # old IK solution, synthetic body height, or successful policy flag.
        state = self._native_bin(world, request["identity"])
        self.grasp.tote.update(position_xyz=list(state["position"]),
                               rotation_xyzw=list(state["quaternion_xyzw"]))
        height = self.grasp.select_elevation(actor, measured, base)
        self.report["pick_rest_preparation"].update(
            actual_recheck_time=now, actual_body_sample=sample.tolist(),
            actual_body_stable_seconds=now - request["stable_since"],
            actual_recheck_source="fresh_host_measured_body_and_native_bin",
            actual_body_information_channel="robot_observable",
            actual_body_provenance="measured_native_pelvis_waist_joints_and_source_FK",
            actual_tote_information_channel="world_fact",
            full_source_preflight=self.grasp.report.get("elevation_ik_preflight"))
        if height is None:
            self.report["rest_preparation_request"].update(status="full_source_preflight_refused", requires_action=False)
            return self._fail("native_stopped_rest_stance_has_no_complete_source_IK", phase=self.phase)
        self.report["rest_preparation_request"].update(status="completed", requires_action=False,
            actual_recheck_time=now)
        request["completed"] = True
        self.grasp.elevation_height = height
        self.phase = request["return_phase"]
        self.grasp._transition("raise" if height > .03 else "retracted_pregrasp", now)
        return self._idle()
