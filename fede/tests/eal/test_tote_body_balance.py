import math

import pytest

from fede.eal.backends.isaac_tote import robot_balance_state
from fede.eal.adapters.base import AdapterError


LIMITS = {"min_base_height": .45, "max_base_height": 1.05, "max_tilt_degrees": 45.}


def test_g1_height_is_relative_to_actual_support_not_world_or_requested_target():
    assert not robot_balance_state("g1_dex3", [0., 0., 1.394], [1., 0., 0., 0.],
        support_height_m=.644, limits=LIMITS)["robot_fallen"]
    assert robot_balance_state("g1_dex3", [0., 0., .82], [1., 0., 0., 0.],
        support_height_m=.644, limits=LIMITS)["robot_fallen"]
    assert robot_balance_state("g1_dex3", [0., 0., .1], [1., 0., 0., 0.],
        limits=LIMITS)["robot_fallen"]


def test_g1_uses_actual_torso_tilt_with_native_threshold():
    angle = math.radians(46) / 2
    assert robot_balance_state("g1_dex3", [0., 0., .75], [1., 0., 0., 0.],
        torso_quaternion=[math.cos(angle), math.sin(angle), 0., 0.], limits=LIMITS)["robot_fallen"]


def test_tiago_wheel_base_height_is_not_humanoid_pelvis_height():
    assert not robot_balance_state("pal_tiago_dual", [0., 0., .04], [1., 0., 0., 0.])["robot_fallen"]


def test_g1_cannot_claim_balance_without_pinned_native_limits():
    with pytest.raises(AdapterError, match="source-verified"):
        robot_balance_state("g1_dex3", [0., 0., .75], [1., 0., 0., 0.])
