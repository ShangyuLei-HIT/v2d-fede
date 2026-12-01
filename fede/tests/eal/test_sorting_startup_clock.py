"""Use native integer ticks and callback dt without weakening physical gates."""
import copy
import struct
from types import SimpleNamespace

import pytest

from tools.run_eal_sorting_native import sorting_can_extend_stability, sorting_stability_extension, verify_sorting_startup


def measured():
    dt = struct.unpack("f", struct.pack("f", .001))[0]
    clock = {"start_tick": 2, "end_tick": 10002, "callbacks": 10000,
             "configured_dt_s": .001, "minimum_callback_dt_s": dt,
             "maximum_callback_dt_s": dt, "callback_duration_s": 10000 * dt}
    evidence = {"completed": True, "requested_physics_seconds": 10.,
                "actual_physics_seconds": 10000 * dt, "pose_correction_during_settling": False,
                "native_clock": clock}
    contract = {"settle_seconds": 10., "settle_ticks": 10000, "physics_hz": 1000,
                "runtime_settings": {"sha256": "settings"}, "controller_identity": {"sha256": "controller"}}
    return evidence, contract


def test_actual_sdk_float32_clock_has_exact_required_physics_ticks():
    evidence, contract = measured()
    assert evidence["actual_physics_seconds"] == 10.000000474974513
    report = verify_sorting_startup(SimpleNamespace(_startup_settle_evidence=evidence), contract)
    assert report["measured_physics_ticks"] == 10000
    assert report["status"] == "passed"


@pytest.mark.parametrize("field,value", [
    ("end_tick", 10001), ("callbacks", 9999), ("configured_dt_s", .002),
    ("minimum_callback_dt_s", .0009999), ("maximum_callback_dt_s", .00101),
    ("callback_duration_s", 10.000001),
])
def test_missing_step_or_changed_timestep_is_rejected(field, value):
    evidence, contract = measured()
    evidence = copy.deepcopy(evidence)
    evidence["native_clock"][field] = value
    with pytest.raises(ValueError, match="actual sorting startup differs"):
        verify_sorting_startup(SimpleNamespace(_startup_settle_evidence=evidence), contract)


def test_extra_native_settling_requires_frozen_policy_and_exact_ticks():
    evidence, contract = measured()
    contract.update(control_hz=250, stability_extension={"maximum_seconds": 10., "increment_seconds": .5})
    evidence["additional_stability_ticks"] = 2000
    clock = evidence["native_clock"]
    clock.update(end_tick=12002, callbacks=12000,
                 callback_duration_s=12000 * clock["minimum_callback_dt_s"])
    evidence["actual_physics_seconds"] = clock["callback_duration_s"]
    assert verify_sorting_startup(SimpleNamespace(_startup_settle_evidence=evidence), contract)["measured_physics_ticks"] == 12000
    del contract["stability_extension"]
    with pytest.raises(ValueError, match="actual sorting startup differs"):
        verify_sorting_startup(SimpleNamespace(_startup_settle_evidence=evidence), contract)


def test_stability_extension_preserves_displacement_and_ground_rejections():
    report = {"status": "fail", "checks": {
        "finite_native_positions": True, "maximum_initial_displacement_below_0p08_m": True,
        "no_rigid_body_center_below_ground": True, "maximum_angular_speed_below_0p3_rad_s": False}}
    assert sorting_can_extend_stability(report)
    report["checks"]["maximum_initial_displacement_below_0p08_m"] = False
    assert not sorting_can_extend_stability(report)
    assert not sorting_can_extend_stability({"status": "pass", "checks": {}})


@pytest.mark.parametrize("policy", [
    {"maximum_seconds": 11., "increment_seconds": .5},
    {"maximum_seconds": 10., "increment_seconds": 0.},
    {"maximum_seconds": float("nan"), "increment_seconds": .5},
    {"maximum_seconds": 10., "increment_seconds": .001},
])
def test_invalid_stability_extension_policy_rejects(policy):
    with pytest.raises(ValueError, match="frozen stability extension"):
        sorting_stability_extension({"control_hz": 250, "stability_extension": policy})
