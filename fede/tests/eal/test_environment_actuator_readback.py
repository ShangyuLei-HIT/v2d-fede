"""Source USD and target tensor tests; fixtures do not qualify task physics."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.environment_actuators import environment_actuator_profile, read_environment_actuator_targets
from fede.eal.schema import sha256


@pytest.fixture
def machine():
    names = ['lift', 'left_front', 'right_front', 'left_rear', 'right_rear']
    profile = {'schema': 'fede.eal.environment_actuator_profile.v1', 'station_id': 'shelf_lift',
        'joint_order': names, 'joints': {name: {'kind': 'prismatic',
            'limits_m': [0., 1.] if name == 'lift' else [-3.88, 3.88],
            'max_target_rate_m_s': .04 if name == 'lift' else .03,
            'max_force_n': 50000. if name == 'lift' else 200.,
            'source_joint_path': '/World/Machine/' + name} for name in names}}
    requested = dict(zip(names, [.8, .25, -.25, .25, -.25]))
    tensor = np.asarray([[requested[name] for name in names]], dtype=np.float32)
    native = SimpleNamespace(get_dof_position_targets=lambda: tensor)
    actuation = SimpleNamespace(dof_names=names,
        _articulation_view=SimpleNamespace(is_physics_handle_valid=lambda: True, _physics_view=native))
    return None, None, profile, requested, tensor, actuation


@pytest.fixture
def usd_machine(machine):
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    configs = {}
    names = machine[2]['joint_order']
    for name in names:
        path = '/World/Machine/' + name
        joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        joint.CreateLowerLimitAttr().Set(0. if name == 'lift' else -3.88)
        joint.CreateUpperLimitAttr().Set(1. if name == 'lift' else 3.88)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'linear')
        drive.CreateTypeAttr().Set('force')
        drive.CreateMaxForceAttr().Set(50000. if name == 'lift' else 200.)
        configs[name] = {'source_joint_path': path, 'max_target_rate_m_s': .04 if name == 'lift' else .03}
    profile = environment_actuator_profile(stage, 'shelf_lift', configs, names)
    requested, tensor, actuation = machine[3:]
    return stage, configs, profile, requested, tensor, actuation


def test_profile_reads_real_usd_limits_and_separates_reference_rate_from_motor_cap(usd_machine):
    stage, configs, profile, *_ = usd_machine
    assert profile['joints']['lift'] == {'kind': 'prismatic', 'limits_m': [0., 1.],
        'max_target_rate_m_s': .04, 'max_force_n': 50000., 'source_joint_path': '/World/Machine/lift'}
    assert profile['joints']['left_front']['max_force_n'] == 200.
    stage.GetPrimAtPath('/World/Machine/lift').GetAttribute('drive:linear:physics:maxForce').Set(40000.)
    changed = environment_actuator_profile(stage, 'shelf_lift', configs, profile['joint_order'])
    assert changed != profile and changed['joints']['lift']['max_force_n'] == 40000.


def test_real_native_precision_is_retained_without_tolerant_target_matching(machine):
    _, _, profile, refs, tensor, actuation = machine
    actual = read_environment_actuator_targets(actuation, profile, refs)
    assert actual['profile_sha256'] == sha256(profile)
    assert actual['native_dtype'] == 'float32' and actual['position_targets']['lift'] == float(tensor[0, 0])
    assert actual['position_targets']['lift'] != refs['lift']
    tensor[0, 0] = np.nextafter(tensor[0, 0], np.float32(1.))
    with pytest.raises(ValueError, match='differs from the submitted'):
        read_environment_actuator_targets(actuation, profile, refs)


@pytest.mark.parametrize('fault', ['order', 'missing_ref', 'nonfinite_ref', 'bounds', 'handle', 'dtype', 'shape', 'nonfinite_tensor'])
def test_missing_or_false_native_target_evidence_rejected(machine, fault):
    _, _, profile, refs, tensor, actuation = machine
    if fault == 'order': actuation.dof_names = list(reversed(actuation.dof_names))
    elif fault == 'missing_ref': refs.pop('lift')
    elif fault == 'nonfinite_ref': refs['lift'] = float('nan')
    elif fault == 'bounds': refs['lift'] = 1.01
    elif fault == 'handle': actuation._articulation_view.is_physics_handle_valid = lambda: False
    elif fault == 'dtype': actuation._articulation_view._physics_view.get_dof_position_targets = lambda: tensor.astype(np.int32)
    elif fault == 'shape': actuation._articulation_view._physics_view.get_dof_position_targets = lambda: np.repeat(tensor, 2, axis=0)
    else: tensor[0, 0] = float('nan')
    with pytest.raises(ValueError): read_environment_actuator_targets(actuation, profile, refs)


@pytest.mark.parametrize('fault', ['disabled', 'wrong_scale', 'travel', 'force', 'rate', 'duplicate'])
def test_invalid_or_mismatched_source_profiles_rejected(usd_machine, fault):
    from pxr import UsdGeom
    stage, configs, profile, *_ = usd_machine
    prim = stage.GetPrimAtPath('/World/Machine/lift')
    if fault == 'disabled': prim.GetAttribute('physics:jointEnabled').Set(False)
    elif fault == 'wrong_scale': UsdGeom.SetStageMetersPerUnit(stage, .01)
    elif fault == 'travel': prim.GetAttribute('physics:upperLimit').Set(0.)
    elif fault == 'force': prim.GetAttribute('drive:linear:physics:maxForce').Set(float('inf'))
    elif fault == 'rate': configs['lift']['max_target_rate_m_s'] = 0.
    else: configs['left_front'] = deepcopy(configs['lift'])
    with pytest.raises(ValueError): environment_actuator_profile(stage, 'shelf_lift', configs, profile['joint_order'])
