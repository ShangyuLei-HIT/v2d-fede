"""Additional action-consumption checks for RoboTwin's planning API."""
from __future__ import annotations

import ast

from .gate import GateError, GateResult, check_program

ACTION_BUILDERS = frozenset({"grasp_actor", "place_actor", "move_by_displacement",
    "move_to_pose", "open_gripper", "close_gripper", "back_to_origin"})


def check_native_program(source, *, require_recovery=False, **kwargs):
    gate = check_program(source, **kwargs)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return gate
    errors = list(gate.errors)
    if gate.ok:
        from .program import RECOVERY_STRATEGIES, ProgramError, parse_program
        try:
            parsed = parse_program(source, **kwargs)
            if require_recovery and not parsed.metadata.get("recovery_strategy"):
                errors.append(GateError(1, 0, "N003", "PROGRAM.recovery_strategy is required; choose "
                                        + ", ".join(sorted(RECOVERY_STRATEGIES))))
        except ProgramError as exc:
            errors.append(GateError(1, 0, "N002", str(exc) + "; allowed recovery strategies: "
                                    + ", ".join(sorted(RECOVERY_STRATEGIES))))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id == "self" and func.attr in ACTION_BUILDERS):
            errors.append(GateError(node.lineno, node.col_offset, "N001",
                f"self.{func.attr} returns an action that is discarded; execute it with self.move(...), "
                "or store it and pass the stored action to self.move/try_move"))
    return GateResult(not errors, errors, version=gate.version + "+native-actions-1")
