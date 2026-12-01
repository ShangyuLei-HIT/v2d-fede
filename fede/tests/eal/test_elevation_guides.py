"""Mechanical travel and measured contact safety; no native qualification claim."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.elevation_guides import GuideCommandRejected, NativeWheelGuides, guide_config, guide_layout


CONFIG = {"center_xyz": [-1., .48, .02], "dimensions_xyz": [4., 1.8, .04],
          "yaw_rad": .13, "deck_prim_path": "/World/Lift/deck", "wheel_guides": {"enabled": True}}


def mechanism():
    value = object.__new__(NativeWheelGuides)
    value.station, value.config, value.rows = copy.deepcopy(CONFIG), guide_config(CONFIG), guide_layout(CONFIG)
    for index, row in enumerate(value.rows):
        row["dof_index"] = index
    value.references = dict.fromkeys((r["joint_name"] for r in value.rows), 0.)
    value.targets, value.mode, value.bay_x = dict(value.references), "open", None
    value.positions, value.velocities = np.zeros(4), np.zeros(4)
    value.actuation = SimpleNamespace(get_joint_positions=lambda: value.positions,
                                     get_joint_velocities=lambda: value.velocities,
                                     get_measured_joint_efforts=lambda: np.array([200.00015, 200., -200., -200.]))
    return value


def world_base(x, y=.34):
    c, s = math.cos(CONFIG["yaw_rad"]), math.sin(CONFIG["yaw_rad"])
    return [CONFIG["center_xyz"][0]+c*x-s*y, CONFIG["center_xyz"][1]+s*x+c*y, .8]


def test_one_mechanism_has_real_travel_for_all_four_bays_without_crossing_jaws():
    for bay in [-1.3, -.65, 0., .65, 1.3]:
        guides = mechanism()
        guides.request_close(world_base(bay))
        for row in guides.rows:
            requested = guides.targets[row["joint_name"]]
            assert row["lower_m"] <= requested <= row["upper_m"]
            assert row["open_local_xyz"][0]+requested == pytest.approx(bay+row["sign"]*.24)
        assert guides.bay_x == pytest.approx(bay)
    with pytest.raises(GuideCommandRejected, match="travel"):
        mechanism().request_close(world_base(1.9))


def test_bay_cannot_be_reselected_while_moving_or_without_physically_open_pads():
    guides = mechanism()
    guides.positions[0] = .2
    with pytest.raises(GuideCommandRejected, match="physically open"):
        guides.request_close(world_base(0.))
    guides.positions[:] = 0.
    guides.request_close(world_base(0.))
    with pytest.raises(GuideCommandRejected, match="another bay"):
        guides.request_close(world_base(.65))
    guides.request_open()
    guides.positions[:] = .2
    assert guides.state()["actual_open"] is False
    guides.positions[:] = 0.
    assert guides.state()["actual_open"] is True
    guides.request_close(world_base(.65))


def test_closed_sensor_requires_all_four_measured_wheel_contacts_and_rejects_wrong_body():
    guides = mechanism()
    guides.request_close(world_base(0.))
    expected = {r["name"]: ["/World/Robot/wheel_"+r["name"]+"/Cylinder"] for r in guides.rows}
    pairs = [(r["body_path"], expected[r["name"]][0]) for r in guides.rows]
    assert guides.state(pairs[:-1], expected)["measured_wheel_contacts_all_four"] is False
    assert guides.state(pairs, expected)["measured_wheel_contacts_all_four"] is True
    wrong = pairs[:-1]+[(guides.rows[-1]["body_path"], "/World/Robot/gripper/palm")]
    state = guides.state(wrong, expected)
    assert state["measured_wheel_contacts_all_four"] is False
    assert state["guides"][-1]["forbidden_robot_contact_colliders"] == ["/World/Robot/gripper/palm"]
    # Preserve the actual solver reaction rather than silently clipping it.
    assert state["guides"][0]["projected_solver_reaction_n"] == 200.00015


@pytest.mark.parametrize("change", [{"open_x_abs_m": 2.}, {"dock_y_local_m": .8},
                                    {"mass_kg": float("nan")}, {"max_target_rate_m_s": 0.},
                                    {"static_friction": -1.}])
def test_invalid_physical_guide_layout_or_contact_parameters_fail_before_authoring(change):
    with pytest.raises(ValueError):
        guide_config({**CONFIG, "wheel_guides": {"enabled": True, **change}})
