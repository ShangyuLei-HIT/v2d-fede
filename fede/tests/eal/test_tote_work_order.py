"""Both bodies must respect physical stacks and native terminal causality."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.g1_exchange_policy import G1ExchangeController
from fede.eal.tote_work_order import ordered_exchange_targets


def workcell():
    targets = [{"slot_id": f"slot{i}", "old_bin_id": f"old{i}",
                "spare_bin_ids": [f"spare{i}"], "reserve_id": f"stack{i // 2}",
                "destination_id": f"cell{i}", "terminal_id": "terminal"} for i in range(4)]
    return {"goal": {"targets": targets}, "workcell": {
        "nominal_totes": [{"id": f"spare{i}", "position_xyz": [i // 2, 0., .3 + .4 * (i % 2)]}
                          for i in range(4)],
        "regions": {f"cell{i}": {"center_xyz": [i % 2, i // 2, 1.],
                                   "support_prim_path": "/Table", "support_yaw_rad": 0.,
                                   "yaw_rad": 0. if i < 2 else 3.141592653589793}
                    for i in range(4)}}}


def test_g1_full_shelf_unstacks_from_top_and_fills_rear_before_front():
    public = workcell()
    before = copy.deepcopy(public)
    controller = G1ExchangeController(public)
    assert [job["slot_id"] for job in controller.jobs] == ["slot3", "slot2", "slot1", "slot0"]
    assert controller.report["planned_replacements"] == ["spare3", "spare2", "spare1", "spare0"]
    controller.jobs[0]["spare_bin_ids"].append("untrusted_change")
    assert public == before


def test_single_slot_chooses_allowed_top_spare_without_modifying_goal():
    public = workcell()
    goal = copy.deepcopy(public["goal"]["targets"][0])
    goal["spare_bin_ids"] = ["spare0", "spare1"]
    public["goal"] = goal
    before = copy.deepcopy(public)
    assert ordered_exchange_targets(public)[0]["spare_bin_ids"] == ["spare1"]
    assert public == before


def test_conflicting_stack_and_delivery_row_assignment_is_rejected():
    public = workcell()
    # The top of stack0 is assigned the front row, while its bottom would
    # have to fill the rear row first. Neither constraint may be skipped.
    public["workcell"]["regions"]["cell0"]["center_xyz"][1] = 2.
    with pytest.raises(ValueError, match="rear-first|top-first"):
        ordered_exchange_targets(public)


def terminal_controller():
    controller = object.__new__(G1ExchangeController)
    controller.grasp = SimpleNamespace(hold_ticks=100)
    controller.report = {"status": "running"}
    controller.terminal_pending = None
    return controller


def test_old_barcode_read_cannot_acknowledge_a_new_submitted_read():
    controller = terminal_controller()
    operation = {"operation": "read_label", "transaction_id": "new_txn", "entity_id": "old0"}
    actor = {"terminal_results": [{"entity_id": "old0", "evidence_id": "old_read", "accepted": True}]}
    command, result = controller._terminal(actor, operation)
    assert command["terminal"] == operation and result is None
    command, result = controller._terminal(actor, operation)
    assert "terminal" not in command and result is None
    actor["terminal_results"].append({"entity_id": "old0", "evidence_id": "new_read", "accepted": True})
    command, result = controller._terminal(actor, operation)
    assert command is None and result["evidence_id"] == "new_read"


@pytest.mark.parametrize("replacement,accepted", [("wrong", True), ("spare0", False)])
def test_native_receipt_must_match_submitted_replacement_and_be_accepted(replacement, accepted):
    controller = terminal_controller()
    operation = {"operation": "scan_exchange", "transaction_id": "txn", "new_bin_id": "spare0"}
    actor = {"terminal_results": []}
    controller._terminal(actor, operation)
    actor["terminal_results"].append({"type": "scan", "transaction_id": "txn", "new_bin_id": replacement,
                                       "receipt_id": "receipt", "accepted": accepted})
    assert controller._terminal(actor, operation) == (None, False)
    assert controller.report["status"] == "failed"


def test_native_confirmation_is_bound_to_its_actual_scan_receipt():
    controller = terminal_controller()
    operation = {"operation": "confirm", "transaction_id": "txn", "new_bin_id": "spare0",
                 "scan_receipt_id": "required_receipt"}
    actor = {"terminal_results": []}
    controller._terminal(actor, operation)
    actor["terminal_results"].append({"type": "confirm", "transaction_id": "txn", "new_bin_id": "spare0",
                                       "scan_receipt_id": "other_receipt", "accepted": True})
    assert controller._terminal(actor, operation) == (None, False)


def test_native_terminal_history_cannot_rewind_after_submission():
    controller = terminal_controller()
    operation = {"operation": "read_label", "transaction_id": "txn", "entity_id": "old0"}
    actor = {"terminal_results": [{"evidence_id": "earlier"}]}
    controller._terminal(actor, operation)
    actor["terminal_results"].clear()
    assert controller._terminal(actor, operation) == (None, False)
    assert controller.report["reason"] == "native_terminal_history_changed"


def arm_controller(*, actual_error, solved_delta):
    controller = object.__new__(G1ExchangeController)
    target = {"left": {"position": np.array([.3, .2, 1.]), "rotation": np.eye(3)}}
    actual = np.eye(4)
    actual[:3, 3] = target["left"]["position"] + [actual_error, 0., 0.]
    controller.phase = "place_old"
    controller.report = {"status": "running"}
    controller.arm_targets = controller.arm_last_time = None
    controller.grasp = SimpleNamespace(
        tote={}, hold_ticks=100, arm_slew_rad_s=.15, profile={"base": {"physics_hz": 1000}},
        _grasp_targets=lambda **kwargs: target,
        kinematics=SimpleNamespace(
            solve=lambda *args, **kwargs: ({"arm_joint": solved_delta}, {"converged": True}),
            frames=lambda *args: {"left_palm": actual}))
    actor = {"sim_time": 1., "joint_names": ["arm_joint"], "joint_positions": [0.],
             "odometry": {"position_xyz": [0., 0., .7], "quaternion_xyzw": [0., 0., 0., 1.]}}
    return controller, actor


def command_arm(controller, actor):
    return controller._arm(actor, position=[0., 0., 1.], quaternion=[0., 0., 0., 1.], lift=0.)


def test_exchange_arm_slews_real_motor_references_instead_of_jumping_to_ik():
    controller, actor = arm_controller(actual_error=.02, solved_delta=1.)
    command, reached = command_arm(controller, actor)
    assert command["joint_positions"]["arm_joint"] == pytest.approx(.015)
    assert not reached
    actor["sim_time"] += .1
    command, reached = command_arm(controller, actor)
    assert command["joint_positions"]["arm_joint"] == pytest.approx(.030)
    assert not reached


def test_joint_solution_agreement_cannot_replace_measured_palm_convergence():
    controller, actor = arm_controller(actual_error=.02, solved_delta=0.)
    _, reached = command_arm(controller, actor)
    assert not reached
    assert controller.report["arm_waypoint"]["position_errors_m"]["left"] == pytest.approx(.02)


def test_redundant_ik_joint_branch_does_not_block_an_actually_reached_palm():
    controller, actor = arm_controller(actual_error=0., solved_delta=1.)
    _, reached = command_arm(controller, actor)
    assert reached


def test_duplicate_arm_clock_cannot_spend_another_reference_step():
    controller, actor = arm_controller(actual_error=.02, solved_delta=1.)
    command_arm(controller, actor)
    assert command_arm(controller, actor) == (None, False)
    assert controller.report["reason"] == "nonmonotonic_arm_reference_clock"


def test_finished_grasp_program_without_actual_free_grip_cannot_begin_transport():
    controller = G1ExchangeController(workcell())

    class FailedGrasp:
        tote = {"id": controller.goal["old_bin_id"]}
        phase = "done"
        report = {"native_grasp_verified": False, "status": "failed"}

        def __call__(self, delivered, public):
            return None

    controller.grasp = FailedGrasp()
    assert controller({"robot_observable": {"sim_time": 1.}, "world_fact": {}}, controller.public) is None
    assert controller.report["status"] == "failed"
    assert controller.phase == "pick_old"
