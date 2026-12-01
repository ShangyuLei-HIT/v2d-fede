"""Strict evidence for native environment motors, separate from robot motors."""
from __future__ import annotations

import copy
import math

from .adapters.base import canonical_hash

PROFILE_SCHEMA='fede.eal.environment_actuator_profile.v1'
STATE_SCHEMA='fede.eal.environment_native_drives.v1'
EVIDENCE_SCHEMA='fede.eal.environment_actuator_evidence.v1'
SAMPLING='every_physics_tick_pre_step'
SOURCE='active_PhysX_articulation_drive_target_tensors'
# Numerical slack for subtraction of accumulated float64 motor references;
# it is not an allowance on physical speed, travel or frozen source limits.
REFERENCE_ROUNDOFF_M=1e-12


def finite(value):
    try:
        return type(value) in (int,float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_profiles(profiles):
    if not isinstance(profiles,list):raise ValueError('environment motor profiles must be an ordered array')
    identifiers=[]
    for profile in profiles:
        if (not isinstance(profile,dict) or set(profile)!={'schema','station_id','joint_order','joints'}
                or profile['schema']!=PROFILE_SCHEMA or not isinstance(profile['station_id'],str)
                or not profile['station_id']):
            raise ValueError('environment motor profile schema or station identity is invalid')
        identifiers.append(profile['station_id'])
        names=profile['joint_order'];joints=profile['joints']
        if (not isinstance(names,list) or not names or any(not isinstance(name,str) or not name for name in names)
                or len(names)!=len(set(names)) or not isinstance(joints,dict) or set(joints)!=set(names)):
            raise ValueError('environment motor profile lacks its complete ordered DOFs')
        paths=[]
        for name,spec in joints.items():
            fields={'kind','limits_m','max_target_rate_m_s','max_force_n','source_joint_path'}
            if not isinstance(spec,dict) or set(spec)!=fields or spec['kind']!='prismatic':
                raise ValueError('environment motor source joint profile is incomplete')
            limits=spec['limits_m'];path=spec['source_joint_path']
            if (not isinstance(limits,list) or len(limits)!=2 or not all(finite(v) for v in limits)
                    or limits[0]>=limits[1] or not finite(spec['max_target_rate_m_s']) or spec['max_target_rate_m_s']<=0
                    or not finite(spec['max_force_n']) or spec['max_force_n']<=0
                    or not isinstance(path,str) or not path.startswith('/') or path.endswith('/')
                    or '\\' in path or any(part in {'.','..',''} for part in path.split('/')[1:])
                    or path.rsplit('/',1)[-1]!=name):
                raise ValueError('environment motor source limits, rate, force or joint path are invalid')
            paths.append(path)
        if len(paths)!=len(set(paths)):
            raise ValueError('environment motor profile repeats a source joint')
    if identifiers!=sorted(set(identifiers)):
        raise ValueError('environment motor profiles must have unique sorted station identities')
    return profiles


def collect_profiles(stations,configs):
    profiles=[];required=False
    for identity,config in configs.items():
        if not isinstance(config,dict) or type(config.get('native_actuator_evidence_required',False)) is not bool:
            raise ValueError('environment motor evidence requirement must be explicit boolean')
        if config.get('native_actuator_evidence_required') is True and identity not in stations:
            raise ValueError('required environment motor station is missing: '+identity)
    for identity,station in sorted(stations.items()):
        config=configs.get(identity,getattr(station,'config',{}))
        station_required=config.get('native_actuator_evidence_required',False)
        if type(station_required) is not bool:
            raise ValueError('environment motor evidence requirement must be explicit boolean')
        required|=station_required
        if not station_required:
            continue  # Old authored stations retain their recorded evidence protocol.
        profile=getattr(station,'native_actuator_profile',None)
        readback=getattr(station,'native_actuator_readback',None)
        if not callable(profile) or not callable(readback):
            if station_required:raise ValueError('required environment motor lacks native profile/readback API: '+identity)
            continue
        value=copy.deepcopy(profile())
        if not isinstance(value,dict) or value.get('station_id')!=identity:
            raise ValueError('environment motor API station identity differs')
        profiles.append(value)
    return validate_profiles(profiles),required


def validate_state(state,profiles,*,previous=None,dt=None):
    import numpy as np
    validate_profiles(profiles)
    if not isinstance(state,dict) or set(state)!={profile['station_id'] for profile in profiles}:
        raise ValueError('environment motor readback lacks every declared station')
    if previous is not None and (not isinstance(previous,dict) or set(previous)!=set(state)
            or not finite(dt) or dt<=0):
        raise ValueError('environment motor reference rate lacks its preceding native tick')
    for profile in profiles:
        identity=profile['station_id'];snapshot=state[identity];names=profile['joint_order']
        fields={'schema','profile_sha256','native_dtype','joint_names','requested_position_targets','position_targets','source'}
        if (not isinstance(snapshot,dict) or set(snapshot)!=fields or snapshot['schema']!=STATE_SCHEMA
                or snapshot['profile_sha256']!=canonical_hash(profile) or snapshot['source']!=SOURCE
                or snapshot['native_dtype'] not in {'float32','float64'} or snapshot['joint_names']!=names):
            raise ValueError('environment motor target evidence lacks exact native source/profile/ordered DOFs')
        requested,applied=snapshot['requested_position_targets'],snapshot['position_targets']
        if any(not isinstance(values,dict) or set(values)!=set(names) for values in (requested,applied)):
            raise ValueError('environment motor target maps lack complete DOFs')
        before=previous[identity] if previous is not None else None
        if before is not None and before['native_dtype']!=snapshot['native_dtype']:
            raise ValueError('environment motor native target dtype changed')
        for name in names:
            value,actual=requested[name],applied[name];spec=profile['joints'][name]
            lo,hi=spec['limits_m']
            if (not finite(value) or not lo<=value<=hi or not finite(actual)
                    or actual!=float(np.asarray(value,dtype=snapshot['native_dtype']))):
                raise ValueError('environment motor target differs from source limits or actual native dtype cast')
            if before is not None:
                old=before['requested_position_targets'][name]
                if abs(value-old)>spec['max_target_rate_m_s']*dt+REFERENCE_ROUNDOFF_M:
                    raise ValueError('environment motor software reference exceeds frozen slew rate')
    return state


def read_state(stations,profiles,*,previous=None,dt=None):
    state={profile['station_id']:copy.deepcopy(stations[profile['station_id']].native_actuator_readback()) for profile in profiles}
    return validate_state(state,profiles,previous=previous,dt=dt)


def make_evidence(profiles,initial,*,initial_physics_tick):
    validate_profiles(profiles);validate_state(initial,profiles)
    if type(initial_physics_tick) is not int or initial_physics_tick<0:
        raise ValueError('environment motor initial target anchor lacks its native physics tick')
    return {'schema':EVIDENCE_SCHEMA,'profiles':copy.deepcopy(profiles),'profiles_sha256':canonical_hash(profiles),
        'initial_state':copy.deepcopy(initial),'initial_physics_tick':initial_physics_tick,'sampling':SAMPLING}


def validate_evidence(result):
    context=result.get('native_episode_context',{})
    required=context.get('environment_actuator_evidence_required',False)
    if type(required) is not bool:raise ValueError('environment motor context requirement is invalid')
    evidence=result.get('environment_actuator_evidence')
    if evidence is None:
        if required or any(key in context for key in ('environment_actuator_profiles','environment_actuator_profiles_sha256')):
            raise ValueError('required guided environment motor evidence is missing')
        return None
    if not required:raise ValueError('environment motor evidence lacks the authored native requirement')
    fields={'schema','profiles','profiles_sha256','initial_state','initial_physics_tick','sampling'}
    if (not isinstance(evidence,dict) or set(evidence)!=fields or evidence['schema']!=EVIDENCE_SCHEMA
            or evidence['sampling']!=SAMPLING):
        raise ValueError('environment motor evidence descriptor schema is invalid')
    profiles=validate_profiles(evidence['profiles'])
    if (not profiles or evidence['profiles_sha256']!=canonical_hash(profiles)
            or context.get('environment_actuator_profiles')!=profiles
            or context.get('environment_actuator_profiles_sha256')!=canonical_hash(profiles)):
        raise ValueError('environment motor profiles differ from independently reconstructed native context')
    validate_state(evidence['initial_state'],profiles)
    observations=result.get('observations',[])
    if (type(evidence['initial_physics_tick']) is not int or not observations
            or evidence['initial_physics_tick']!=observations[0].get('physics_tick')):
        raise ValueError('environment motor initial target anchor is not the initial native boundary')
    if 'native_step_journal' not in result:raise ValueError('environment motor evidence requires its complete physical step journal')
    return evidence
