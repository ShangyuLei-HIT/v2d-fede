import pytest

from fede.eal.backends.isaac_tote import validate_command


PROFILE = {"joints": {"wheel": {"control": "velocity", "control_limits": [-5., 5.]},
    "arm": {"control": "position", "limits": [-1., 2.]}}}


def test_native_controls_clip_to_real_actuator_limits():
    assert validate_command({"joint_positions": {"arm": 4.}, "joint_velocities": {"wheel": -9.}}, PROFILE) == {
        "hold_ticks": 6, "joint_positions": {"arm": 2.}, "joint_velocities": {"wheel": -5.}}


@pytest.mark.parametrize("command", [
    {"set_object_pose": {}}, {"hold_ticks": 13}, {"hold_ticks": True},
    {"joint_positions": {"wheel": 0.}}, {"joint_velocities": {"unknown": 0.}},
    {"joint_positions": {"arm": float("nan")}}, {"joint_velocities": {"wheel": True}},
    {"terminal": {"operation": "set_success"}},
])
def test_native_commands_reject_pose_writes_invalid_modes_and_sample_gaps(command):
    with pytest.raises(ValueError):
        validate_command(command, PROFILE)


@pytest.mark.parametrize("operation", [
    {"operation": "read_label", "transaction_id": "t", "entity_id": "loaded_tote", "accepted": True},
    {"operation": "read_label", "transaction_id": "t", "entity_id": "loaded_tote", "camera": {}},
    {"operation": "scan_exchange", "transaction_id": "t", "new_bin_id": "spare_tote_01", "sim_time": 999},
    {"operation": "scan_exchange", "new_bin_id": "spare_tote_01"},
    {"operation": "confirm", "transaction_id": "t", "new_bin_id": "spare_tote_01"},
    {"operation": "confirm", "transaction_id": "", "new_bin_id": "spare_tote_01", "scan_receipt_id": "s"},
])
def test_terminal_parameter_contract_is_checked_before_any_actuator_apply(operation):
    with pytest.raises(ValueError):
        validate_command({"joint_positions": {"arm": 1.0}, "terminal": operation}, PROFILE)
