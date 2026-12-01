from pathlib import Path

import numpy as np
import pytest

from tools.probe_tiago_wheel_navigation import ideal_rolling_twist, regressions, source_wheels


@pytest.mark.parametrize('heading,final', [(0.,False),(.05,False),(.5,False),(-.5,False),(.5,True)])
def test_sorting_adapter_reuses_existing_tiago_wheel_law(heading,final):
    from fede.eal.scenes.embodiments import native_profile
    from fede.eal.logistics_navigation import tiago_navigation_wheels
    from fede.eal.tiago_exchange_policy import TiagoPhasePolicy
    from test_tiago_exchange_policy import actor_for
    profile = native_profile('pal_tiago_dual')
    distance = 0. if final else 1.
    phase = {'op':'navigate','xy':[distance*np.cos(heading), distance*np.sin(heading)],
        'yaw':heading,'position_tolerance_m':.015,'yaw_tolerance_rad':.015,'timeout_s':20.,
        'max_forward_wheel_rad_s':min(2.,.15/profile['base']['wheel_radius_m'])}
    controller = TiagoPhasePolicy(profile, {'navigation':{'bounds_xy':[[-5.,-5.],[5.,5.]],'obstacles':[]}}, [phase])
    command = controller(actor_for(profile), {})
    wheels = tiago_navigation_wheels(profile,heading,distance,final=final,yaw_tolerance=.015)
    assert command['joint_velocities'] == wheels
    for name,value in wheels.items():
        low, high = profile['joints'][name]['control_limits']
        assert low <= value <= high


def test_all_source_wheel_axes_have_the_same_positive_rolling_direction():
    wheels = source_wheels(Path("assets/robots/pal_tiago_dual/source/tiago_dual.xml"))
    assert len(wheels) == 4
    for wheel in wheels:
        assert np.allclose(wheel["axis_base_xyz"], [0, 1, 0])
        assert np.allclose(wheel["positive_rolling_base_xyz"], [1, 0, 0])
        assert abs(wheel["ground_contact_centroid_base_xyz_m"][2]) < 1e-12
    forward = ideal_rolling_twist(wheels, dict.fromkeys([w["joint"] for w in wheels], 1.0))
    assert np.allclose(forward, [0.0762, 0, 0])
    counterclockwise = ideal_rolling_twist(
        wheels, {w["joint"]: -4.0 if "left" in w["joint"] else 4.0 for w in wheels}
    )
    assert counterclockwise[2] > 0
    assert np.allclose(counterclockwise[:2], [0, 0])


def test_no_lateral_slip_constraints_forbid_pure_four_cylinder_yaw():
    # vy + omega*x must vanish at both front and rear axles. Subtracting
    # those equalities forces omega=0, irrespective of wheel-rate sign choice.
    lateral = np.array([[1.0, 0.244], [1.0, -0.244]])
    assert np.linalg.matrix_rank(lateral) == 2
    assert np.allclose(lateral @ [0.0, 1.0], [0.244, -0.244])


def test_common_speed_trim_converges_when_authority_is_sufficient_and_is_bounded():
    report = regressions()
    assert report["passed_all_feasible_cases"]
    assert abs(report["noise_and_bias_step_case"]["final_forward_m_s"]) < 0.003
    assert report["noise_and_bias_step_case"]["max_abs_wheel_rad_s"] <= 5.0
    # Saturation keeps actuator targets bounded but cannot cancel an arbitrary
    # disturbance. This regression must not incorrectly call it converged.
    saturated = report["insufficient_trim_authority_case"]
    assert saturated["max_abs_trim_rad_s"] == 1.0
    assert saturated["final_forward_m_s"] > 0.04
    assert report["insufficient_authority_is_detectable_not_claimed_converged"]
