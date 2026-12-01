"""Independent source dynamics geometry checks for the empty-hand scan preset."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.tiago_camera import solve_head_aim, tiago_head_camera_mount
from fede.eal.tiago_exchange_program import _fold_targets
from fede.eal.tiago_kinematics import TiagoKinematics
from fede.eal.tiago_scan_posture import low_hands_scan_targets

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def source():
    mujoco = pytest.importorskip('mujoco')
    profile = json.loads((ROOT/'assets/robots/pal_tiago_dual/profile.json').read_text())
    path = ROOT/'assets/robots/pal_tiago_dual/source/tiago_dual.xml'
    return mujoco, profile, TiagoKinematics(path, profile), mujoco.MjModel.from_xml_path(str(path))


def forward(mujoco, model, joints, base=None):
    data = mujoco.MjData(model)
    if base is not None:
        data.qpos[:3] = base[:3, 3]
        quat = Rotation.from_matrix(base[:3, :3]).as_quat()
        data.qpos[3:7] = np.r_[quat[3], quat[:3]]
    for name, value in joints.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)
    return data


def test_fold_to_low_hands_avoids_source_arm_self_collision(source):
    mujoco, profile, _, model = source
    initial = _fold_targets(profile)
    target = low_hands_scan_targets(profile)
    for fraction in np.linspace(0., 1., 41):
        joints = {name: initial.get(name, .003)*(1-fraction)+value*fraction for name,value in target.items()}
        data = forward(mujoco, model, joints)
        for contact in data.contact:
            bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
                for g in (contact.geom1, contact.geom2)]
            if any('arm_' in name or 'gripper_' in name for name in bodies):
                assert contact.dist >= -1e-5, (fraction, bodies, contact.dist)


@pytest.mark.parametrize(('stand','height','slot'),[(1.01,.748,True),(1.10,.748,True),(1.15,1.231,False)])
def test_low_hands_clear_five_source_camera_rays(source, stand, height, slot):
    mujoco, profile, kin, model = source
    target = low_hands_scan_targets(profile)
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler('z', 35., degrees=True).as_matrix()
    label = np.array([0., stand-(.24 if slot else .202217266), height])
    aim, quality = solve_head_aim(kin, target, base, label)
    assert quality['pointing_error_rad'] < .01
    joints = {**target, **aim}
    data = forward(mujoco, model, joints, base)
    camera = kin.frames(joints, base)['head_2_link'] @ tiago_head_camera_mount()
    eye = camera[:3, 3]
    corners = label+np.array([[-.115,0,-.055],[.115,0,-.055],[.115,0,.055],[-.115,0,.055]])
    for point in [label, *corners]:
        delta = point-eye
        distance = np.linalg.norm(delta)
        hit = mujoco.mj_ray(model,data,eye,delta/distance,None,True,-1,np.array([-1],dtype=np.int32))
        assert hit < 0 or hit >= distance-.005, (point, hit)


def test_source_fk_places_both_wrists_below_the_location_sightline(source):
    _, profile, kin, _ = source
    frames = kin.frames(low_hands_scan_targets(profile))
    assert np.linalg.norm(frames['left_grasp'][:3,3]-[.1,.4,.75]) < 1e-5
    assert np.linalg.norm(frames['right_grasp'][:3,3]-[.1,-.4,.75]) < 1e-5
