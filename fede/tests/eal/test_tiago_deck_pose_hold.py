"""Feedback is measured, bounded and reset after genuine navigation."""
import math

from fede.eal.tiago_deck_pose_hold import TiagoDeckPoseHold


def actor(time, x=0., yaw=0., velocity=0.):
    return {"sim_time": time, "odometry": {"position_xyz": [x, 0., .8],
        "quaternion_xyzw": [0., 0., math.sin(yaw/2), math.cos(yaw/2)],
        "pose_window_ready": True, "pose_window_velocity_xyz": [velocity, 0., 0.],
        "linear_velocity": [100., 100., 100.]}}


def test_pose_hold_uses_actual_history_bounds_wheels_and_prevents_integral_windup():
    control = TiagoDeckPoseHold(.0762)
    assert control.command(actor(0.), .05)[:2] == (0., 0.)
    for step in range(1, 101):
        left, right, evidence = control.command(actor(step*.05, -.1, .5), .05)
        assert abs((left+right)/2) <= .5
        assert abs((right-left)/2) <= .6+1e-12
    assert control.integral == 0.  # saturated turn cannot accumulate hidden effort
    assert evidence["source"] == "actual_native_base_odometry"
    control.reset()
    assert control.command(actor(6., 2., .5), .05)[:2] == (0., 0.)
