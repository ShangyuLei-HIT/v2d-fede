"""Source FK/collision conversion contracts; run in the planner environment."""
import json
import numpy as np
import pytest


@pytest.mark.parametrize('robot', ['g1_dex3', 'pal_tiago_dual'])
def test_source_planning_model_retains_frames_joint_order_and_collision_solids(tmp_path, robot):
    pytest.importorskip('yaml')
    URDF = pytest.importorskip('yourdfpy').URDF
    from fede.eal.logistics_planning_models import ROOT, build_model
    from fede.eal.scenes.embodiments import native_profile
    from fede.eal.g1_kinematics import G1Kinematics
    from fede.eal.tiago_kinematics import TiagoKinematics
    import yaml
    profile = native_profile(robot)
    path = build_model(robot, profile, tmp_path / 'models')
    cfg = yaml.safe_load(path.read_text())['robot_cfg']['kinematics']
    info = json.loads((path.parent/'provenance.json').read_text())
    urdf = URDF.load(path.parent/'robot.urdf', load_meshes=False, load_collision_meshes=False)
    model = G1Kinematics() if robot == 'g1_dex3' else TiagoKinematics(ROOT/'assets/robots/pal_tiago_dual/source/tiago_dual.xml', profile)
    rng = np.random.default_rng(727)
    for _ in range(5):
        joints = {name: 0. for name in info['source_joint_order']}
        for side in ('left', 'right'):
            names = profile['joint_groups'][side+'_arm']
            for name in names:
                bounds = profile['joints'][name].get('control_limits', profile['joints'][name].get('limits'))
                joints[name] = float(rng.uniform(*bounds))
        urdf.update_cfg(joints)
        reference = model.frames(joints, np.eye(4))
        for side in ('left', 'right'):
            # G1's compatibility URDF uses rounded source quaternions; the
            # planning URDF retains normalized native MJCF transforms.
            np.testing.assert_allclose(urdf.get_transform(side+'_planning_tcp'),
                reference[side+('_palm' if robot == 'g1_dex3' else '_grasp')], atol=1e-5, rtol=0)
    assert 100 < sum(len(values) for values in cfg['collision_spheres'].values()) < 2000
    assert len(cfg['collision_spheres']['left_carried_geometry']) == 256
    assert set(profile['joint_groups']['left_arm']) <= set(info['source_joint_order'])
    assert build_model(robot, profile, tmp_path/'models') == path


def test_collision_cover_contains_box_corners_and_interior():
    from fede.eal.logistics_planning_models import cover_box
    rng = np.random.default_rng(727)
    low, high = np.array([-.2,-.1,-.05]), np.array([.2,.1,.05])
    spheres = cover_box(low, high)
    centers = np.array([s['center'] for s in spheres])
    radii = np.array([s['radius'] for s in spheres])
    points = np.r_[rng.uniform(low, high, (1000,3)), [low,high,[0,0,0]]]
    assert np.all(np.any(np.linalg.norm(points[:,None]-centers[None,:],axis=-1) <= radii,axis=1))


def test_tiago_wrist_sphere_exception_keeps_exact_source_mesh_rejection():
    pytest.importorskip('mujoco')
    from fede.eal.logistics_planning_models import source_pair_collisions
    clear = {'arm_left_6_joint':0.,'arm_right_6_joint':0.}
    colliding = {'arm_left_6_joint':-1.4,'arm_right_6_joint':-1.4}
    assert source_pair_collisions('pal_tiago_dual',[clear]) == []
    found = source_pair_collisions('pal_tiago_dual',[clear,colliding])
    assert found[0]['sample'] == 1
    assert found[0]['penetration_m'] > .001
