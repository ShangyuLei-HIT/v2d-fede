"""Explicit unscored loaded-tote pickup prefix using unchanged source recipes.

The full native work order and grader remain authoritative. This helper does
not draft dispatch/spare/scanning suffixes and never claims a complete exchange.
"""
from __future__ import annotations
import copy
import math
import numpy as np
from scipy.spatial.transform import Rotation


def build_loaded_pickup_phases(public, profile):
    from . import tiago_exchange_program as recipe
    from .tiago_procedural_reference import contact_phases
    from .tote_work_order import ordered_exchange_targets
    selected = copy.deepcopy(public)
    selected['goal'] = ordered_exchange_targets(selected)[0]
    if selected['workcell'].get('procedural') is not True:
        raise ValueError('loaded_tote_tools_v1 requires the disclosed procedural source family')
    approach = recipe.choose_public_approach(selected, profile)
    source = approach['nominal_tote']
    # Separate short qualification action contract: 10.5cm fork motion.
    # Sealed q12 exposed ~2.26cm aperture take-up and a saturated left
    # wrist. Reserve the original .15rad compensation authority and use
    # legal torso travel; the original source solver and guards remain.
    # q14's .34 m torso left the final rigid target outside the unchanged
    # .05 rad orientation gate even in source IK (.0564 rad at the final
    # measured base). Use the legal .3465 m torso endpoint to recover reach;
    # this is planning authority, not contact/physical-success evidence.
    contact = contact_phases(source, profile, name='loaded', lift=.105)
    lift_phase = next(phase for phase in contact if phase['name'] == 'loaded_lift_contact')
    lift_phase.update(torso=.3465, ik_joint_trust_region_rad=.06,
                      ik_joint_limit_reserve={'arm_left_5_joint': [0., .15]})
    return [
        {'name':'fold_arms_source_draft','op':'joint_interpolate',
         'targets':recipe._fold_targets(profile),'duration_s':3.,'timeout_s':15.},
        recipe._navigate('plan_far_target_approach',approach['far_xy'],radius=.75,speed=3.),
        recipe._rotate('face_selected_shelf_before_scanning',approach['yaw']),
        recipe._navigate('short_front_docking',approach['dock_xy'],radius=.42,speed=.8,timeout=80.),
        *contact,
    ]


def original_support_gate(world, initial, public, task_spec):
    """Read-only native facts; no consumer acknowledgement can satisfy this."""
    from .tasks.tote_exchange import _region_contains, _region_frame
    if world.get('physics_valid') is not True or world.get('robot_fallen') is not False:
        raise ValueError('loaded_tools_native_physics_or_balance_invalid')
    identity, support = initial['tote_id'], initial['original_support_id']
    tote = world['tote_exchange']['bins'][identity]
    if tote.get('support_id') != support:
        return False
    region = public['workcell']['regions'].get(support)
    if region is None or not _region_contains(tote['position'],region):
        raise ValueError('original_support_return_is_outside_frozen_native_region')
    rotation=Rotation.from_quat(tote['quaternion_xyzw']).as_matrix()
    tilt=math.acos(float(np.clip(rotation[2,2],-1.,1.)))
    yaw=math.atan2(rotation[1,0],rotation[0,0])
    _, expected_yaw=_region_frame(region)
    yaw_error=abs((yaw-expected_yaw+math.pi)%(2*math.pi)-math.pi)
    limits=task_spec['thresholds']
    if tilt>limits['max_tilt_rad'] or yaw_error>limits['max_slot_yaw_error_rad']:
        raise ValueError('original_support_return_orientation_outside_frozen_native_limits')
    return True


def final_native_return_evidence(delivered, initial, public, task_spec):
    """Use the actual task's unmodified containment and placement predicates."""
    from .tasks.tote_exchange import _inside, _placement
    world=delivered['world_fact']
    if not original_support_gate(world,initial,public,task_spec):
        raise ValueError('original_support_not_measured_after_source_release')
    identity,support=initial['tote_id'],initial['original_support_id']
    state=world['tote_exchange'];tote=state['bins'][identity]
    region=public['workcell']['regions'][support]
    placed=_placement(tote,region,support,task_spec['thresholds'],slot=True)
    checks={}
    for product in initial['expected_product_ids']:
        item=state['products'][product]
        checks[product]=bool(_inside(item,tote,task_spec['product_geometry'][product],
            task_spec['bin_geometry'][identity],task_spec['thresholds']['containment_tolerance_m'])
            and item.get('damaged') is False and item.get('recoverable') is True)
    return {'information_channel':'world_fact',
        'provenance':'fresh_bound_actual_PhysX_body_contact_state_and_frozen_native_predicates',
        'source_sample_id':delivered.get('sample_id'),
        'source_time_s':delivered['robot_observable']['sim_time'],
        'native_placement':bool(placed),'native_containment':checks,
        'all_expected_products_contained':all(checks.values()),
        'complete':bool(placed and all(checks.values())),
        'placed_world':copy.deepcopy(state),
        'predicate_names':['tasks.tote_exchange._inside','tasks.tote_exchange._placement'],
        'frozen_containment_tolerance_m':task_spec['thresholds']['containment_tolerance_m'],
        'native_task_success_claimed':False,'completed_exchange_claimed':False}


def build_original_tiago_release_suffix(public, profile, initial):
    """Select the existing replacement placement's post-support suffix only."""
    from .tiago_procedural_reference import contact_phases
    source=copy.deepcopy(next(t for t in public['workcell']['nominal_totes']
                              if t['id']==initial['tote_id']))
    state=initial['initial_tote']
    target={**copy.deepcopy(source),'position_xyz':list(state['position']),
            'rotation_xyzw':list(state['quaternion_xyzw'])}
    # Exact existing replacement recipe parameters. Extend/lower are not
    # selected or executed: support was already measured by the native host.
    phases=contact_phases(source,profile,name='loaded_return',placement=True,
        target=target,high_z=target['position_xyz'][2]+.25,torso=.3465)
    start=next(i for i,p in enumerate(phases) if p['name']=='loaded_return_settle_support')
    suffix=phases[start:]
    if any(p['name'].endswith(('_extend','_lower_support')) for p in suffix):
        raise ValueError('source_release_suffix_must_not_repeat_descent')
    return suffix


class G1OriginalSourceRelease:
    """Original finger open / measured hold / original safe-retract helpers."""
    def __init__(self, body, delivered, initial, public, task_spec):
        self.body,self.initial,self.public,self.task_spec=body,initial,public,task_spec
        actor=delivered['robot_observable']
        measured=dict(zip(actor['joint_names'],actor['joint_positions']))
        frames=body.grasp.kinematics.frames(measured,body._base(actor))
        self.hold={side:{'position':frames[side+'_palm'][:3,3].copy(),
                         'rotation':frames[side+'_palm'][:3,:3].copy()} for side in ['left','right']}
        self.phase='release';self.since=None;self.phase_start=float(actor['sim_time'])
        self.status='running';self.failure_reason=None
        body._transition('release_return_tools',self.phase_start)

    def __call__(self, delivered):
        from .tasks.tote_exchange import _placement
        actor,world=delivered['robot_observable'],delivered['world_fact']
        now=float(actor['sim_time'])
        if not original_support_gate(world,self.initial,self.public,self.task_spec):
            raise ValueError('original_support_lost_during_native_source_release')
        if self.phase=='release':
            targets=self.hold  # actual first-support FK hold; no second downward motion
        else:
            state=self.initial['initial_tote']
            targets=self.body._placement_targets(state['position'],state['quaternion_xyzw'],
                                                  lift=.10,retract=.14)
        command,reached=self.body._targets(actor,targets)
        self.body._fingers(command,closed=False)
        if command is None or self.body.report.get('status')=='failed':
            self.status='failed';self.failure_reason=self.body.report.get('reason')
            return None
        if self.phase=='release':
            identity,support=self.initial['tote_id'],self.initial['original_support_id']
            placed=_placement(world['tote_exchange']['bins'][identity],
                self.public['workcell']['regions'][support],support,self.task_spec['thresholds'],slot=True)
            self.since=now if placed and self.since is None else self.since if placed else None
            if self.since is not None and now-self.since>=1.:
                self.phase='retract';self.phase_start=now
                self.body._transition('retract_return_tools',now)
        elif reached and now-self.phase_start>.5:
            self.status='complete'
        return command


class LoadedToteToolsController:
    """Root-local source prefix, actual-support handoff and source release."""
    def __init__(self, body, robot, public, profile, initial, task_spec):
        self.body,self.robot,self.public,self.profile=body,robot,copy.deepcopy(public),profile
        self.initial,self.task_spec=copy.deepcopy(initial),copy.deepcopy(task_spec)
        if robot=='pal_tiago_dual':
            self.initial['pickup_action_contract']={
                'revision':'tiago_loaded_tools_0105m_authority_v3',
                'scope':'loaded_tote_tools_v1_only',
                'qualification_lift_target_m':.105,'legacy_lift_target_m':.15,
                'qualification_lift_target_kind':'source_recipe_tcp_height_offset',
                'required_actual_tote_lift_m':.07,
                'qualification_lift_torso_target_m':.3465,
                'qualification_lift_ik_trust_region_rad':.06,
                'qualification_lift_joint_limit_reserve':{'arm_left_5_joint':[0.,.15]},
                'original_full_exchange_pickup_completed':False,
                'source_pose_contact_motor_guards_unchanged':True}
        self.stage='pickup';self.release=None;self.failure_reason=None
        self.final_evidence=None;self._status='running';self.pickup_complete=False

    @property
    def status(self):
        return self._status

    @staticmethod
    def _source_phase(source):
        phase = getattr(source, 'phase', None)
        phases = getattr(source, 'phases', ())
        index = getattr(source, 'phase_index', None)
        if phase is None and type(index) is int and 0 <= index < len(phases):
            phase = phases[index].get('name')
        return phase

    @property
    def phase(self):
        return self._source_phase(self.body) if self.stage=='pickup' else {
            'handoff':'loaded_pickup_handoff','release':'loaded_source_release',
            'complete':'source_release_complete','failed':
            'source_pickup_failed' if getattr(self,'failed_stage',None)=='pickup'
            else 'source_release_failed'}[self.stage]

    @property
    def report(self):
        base=getattr(self.body,'report',{})
        result=copy.deepcopy(base) if isinstance(base,dict) else {}
        result.update(status=self.status,qualification_scope='unscored_loaded_tote_tools_v1',
                      completed_exchange_claimed=False,native_task_success_claimed=False,
                      source_pickup_controller_complete=self.pickup_complete)
        if self.stage=='failed':
            result['failed_stage']=getattr(self,'failed_stage',None)
            result['failure_reason']=self.failure_reason
            result['source_failure']=copy.deepcopy(getattr(self,'source_failure',None))
        if self.pickup_complete:
            result['loaded_tools_handoff']={**copy.deepcopy(self.initial),
                'phase':'loaded_pickup_handoff','source_pickup_controller_complete':True}
            result['source_release']={'stage':self.stage,'complete':self.stage=='complete',
                'source':'original_body_release_suffix_without_extend_or_lower',
                'native_final_evidence':copy.deepcopy(self.final_evidence)}
        return result

    def _fail(self,reason):
        self.failed_stage=self.stage if self.stage!='failed' else getattr(self,'failed_stage',None)
        source=self.body if self.failed_stage=='pickup' else self.release
        source_report=getattr(source,'report',{})
        source_reason=getattr(source,'failure_reason',None) or source_report.get('reason')
        source_phase=self._source_phase(source)
        self.source_failure={'stage':self.failed_stage,'phase':source_phase,'reason':source_reason}
        if source_reason and source_reason not in reason:
            reason=reason+':'+str(source_reason)
        self.failure_reason=reason;self.stage='failed';self._status='failed'
        return None

    def refresh_native_final_checks(self, delivered):
        if self.stage=='complete':
            try:
                self.final_evidence=final_native_return_evidence(delivered,self.initial,self.public,self.task_spec)
                if not self.final_evidence['complete']:
                    self._fail('fresh_native_return_or_containment_no_longer_valid')
            except (ValueError,KeyError,TypeError,IndexError) as exc:
                self._fail('fresh_native_return_evidence_invalid:'+str(exc))

    def __call__(self, delivered, public):
        try:
            world,actor=delivered['world_fact'],delivered['robot_observable']
            if world.get('physics_valid') is not True or world.get('robot_fallen') is not False:
                raise ValueError('loaded_tools_native_physics_or_balance_invalid')
            if self.stage=='failed':return None
            if self.stage=='complete':
                self.refresh_native_final_checks(delivered);return None
            if self.stage=='pickup':
                source_input=delivered if self.robot=='g1_dex3' else actor
                command=self.body(source_input,public)
                status=getattr(self.body,'status',None) or getattr(self.body,'report',{}).get('status')
                if status=='failed':return self._fail('source_pickup_failed')
                if command is not None:return command
                if status not in {'loaded_pickup_complete','complete'}:
                    return self._fail('source_pickup_stopped_without_completion')
                self.pickup_complete=True
                self.stage='handoff'
                return None
            if self.stage=='handoff':
                if not original_support_gate(world,self.initial,self.public,self.task_spec):
                    tote=world['tote_exchange']['bins'][self.initial['tote_id']]
                    held={side for side in ['left','right']
                          if any(side in str(link) for link in tote.get('held_by',[]))}
                    if held!={'left','right'}:
                        raise ValueError('loaded_tote_custody_lost_before_original_support')
                    return None
                if self.robot=='g1_dex3':
                    self.release=G1OriginalSourceRelease(self.body,delivered,self.initial,self.public,self.task_spec)
                else:
                    from .tiago_exchange_policy import TiagoPhasePolicy
                    layout={'navigation':copy.deepcopy(self.public['workcell']['navigation']),
                            'physics_hz':self.public['workcell']['physics_hz'],
                            'hold_ticks':round(self.public['workcell']['physics_hz']/20)}
                    self.release=TiagoPhasePolicy(self.profile,layout,
                        build_original_tiago_release_suffix(self.public,self.profile,self.initial))
                self.stage='release'
            if not original_support_gate(world,self.initial,self.public,self.task_spec):
                raise ValueError('original_support_lost_during_source_release')
            command=(self.release(delivered) if self.robot=='g1_dex3' else self.release(actor,public))
            if self.release.status=='failed':return self._fail('original_source_release_failed')
            if self.release.status=='complete':
                self.final_evidence=final_native_return_evidence(delivered,self.initial,self.public,self.task_spec)
                if not self.final_evidence['complete']:return self._fail('native_final_containment_or_placement_failed')
                self.stage='complete';self._status='source_release_complete'
            return command
        except (ValueError,KeyError,TypeError,IndexError,ImportError) as exc:
            return self._fail('loaded_tools_source_precondition:'+str(exc))
