"""Static AST gate for generated FEDE programs, including numeric capabilities."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass, field

from .numeric_policy import FORBIDDEN_ATTRIBUTES, LINALG_FUNCTIONS, NUMPY_NAMES
from .version import GATE_VERSION


@dataclass(frozen=True)
class GateError:
    line: int
    column: int
    rule: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {"line": self.line, "column": self.column, "rule": self.rule, "msg": self.message}


@dataclass
class GateResult:
    ok: bool
    errors: list[GateError] = field(default_factory=list)
    version: str = GATE_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "status": "pass" if self.ok else "reject",
            "errors": [error.to_dict() for error in self.errors],
        }


DEFAULT_SELF_ATTRS = frozenset(
    {
        "mem",
        "rng",
        "grasp_actor",
        "place_actor",
        "move_by_displacement",
        "move_to_pose",
        "open_gripper",
        "close_gripper",
        "back_to_origin",
        "move",
        "try_move",
        "delay",
        "get_arm_pose",
        "gripper_opening",
        "get_grasp_pose",
        "held_actor",
        "mark",
    }
)
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "__import__",
        "type",
        "object",
        "super",
        "memoryview",
        "exit",
        "quit",
        "help",
    }
)
ALLOWED_EXCEPTS = frozenset(
    {"PlanningError", "ApiArgumentError", "ValueError", "ZeroDivisionError"}
)
FORBIDDEN_NODES = {
    ast.Import: "G001",
    ast.ImportFrom: "G001",
    ast.Global: "G002",
    ast.Nonlocal: "G002",
    ast.With: "G003",
    ast.AsyncWith: "G003",
    ast.AsyncFunctionDef: "G004",
    ast.Await: "G005",
    ast.Yield: "G006",
    ast.YieldFrom: "G006",
    ast.ClassDef: "G007",
}


def _constant_int(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    return None


class _Checker(ast.NodeVisitor):
    def __init__(self, errors: list[GateError], self_attrs: set[str] | None):
        self.errors = errors
        self.self_attrs = self_attrs

    def error(self, node: ast.AST, rule: str, message: str) -> None:
        self.errors.append(
            GateError(getattr(node, "lineno", 1), getattr(node, "col_offset", 0), rule, message)
        )

    def generic_visit(self, node: ast.AST) -> None:
        for kind, rule in FORBIDDEN_NODES.items():
            if isinstance(node, kind):
                self.error(node, rule, f"node {kind.__name__} is not allowed")
                return
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_"):
            self.error(node, "G010", "underscore-prefixed names are not allowed")
        if node.id in FORBIDDEN_NAMES:
            self.error(node, "G011", f"builtin {node.id} is not allowed")
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        if node.arg.startswith("_") or node.arg in FORBIDDEN_NAMES:
            self.error(node, "G010", "private or forbidden argument names are not allowed")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name.startswith("_") or node.name in FORBIDDEN_NAMES:
            self.error(node, "G010", "private or forbidden function names are not allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self.error(node, "G010", "underscore-prefixed attributes are not allowed")
        if node.attr == "random" and isinstance(node.value, ast.Name) and node.value.id == "np":
            self.error(node, "G013", "np.random is not allowed; use self.rng")
        if node.attr in FORBIDDEN_ATTRIBUTES:
            self.error(node, "G015", f"attribute {node.attr} is outside the numeric capability contract")
        if isinstance(node.value, ast.Name) and node.value.id == "np" and node.attr not in NUMPY_NAMES:
            self.error(node, "G015", f"np.{node.attr} is not an allowed numeric API")
        if (isinstance(node.value, ast.Attribute) and node.value.attr == "linalg"
                and isinstance(node.value.value, ast.Name) and node.value.value.id == "np"
                and node.attr not in LINALG_FUNCTIONS):
            self.error(node, "G015", f"np.linalg.{node.attr} is not an allowed numeric API")
        if isinstance(node.ctx, ast.Store) and node.attr != "mem":
            self.error(node, "G016", "object attributes are read-only; update self.mem items or array indices")
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and self.self_attrs is not None
            and node.attr not in self.self_attrs
        ):
            self.error(node, "G012", f"self.{node.attr} is not in the capability manifest")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        if isinstance(function, ast.Name) and function.id in FORBIDDEN_NAMES:
            self.error(node, "G011", f"builtin {function.id} is not allowed")
        if (
            isinstance(function, ast.Attribute)
            and function.attr == "random"
            and isinstance(function.value, ast.Name)
            and function.value.id == "np"
        ):
            self.error(node, "G013", "np.random is not allowed; use self.rng")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name and (node.name.startswith("_") or node.name in FORBIDDEN_NAMES):
            self.error(node, "G010", "private or forbidden exception aliases are not allowed")
        if node.type is None:
            self.error(node, "G014", "bare except is not allowed")
        elif isinstance(node.type, ast.Name):
            if node.type.id not in ALLOWED_EXCEPTS:
                self.error(node, "G014", "only API exceptions may be caught")
        elif isinstance(node.type, ast.Tuple):
            for item in node.type.elts:
                if not isinstance(item, ast.Name) or item.id not in ALLOWED_EXCEPTS:
                    self.error(node, "G014", "only API exceptions may be caught")
        else:
            self.error(node, "G014", "exception type must be a permitted name")
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
        ) and node.iter.args:
            bound = _constant_int(node.iter.args[-1])
            if bound is not None and bound > 1000:
                self.error(node, "G020", "range upper bound exceeds 1000")
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        # A while loop is acceptable when its body calls a facade method.  The
        # executor still applies the runtime tick/wall budget.
        has_facade_call = any(
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and isinstance(item.func.value, ast.Name)
            and item.func.value.id == "self"
            for item in ast.walk(node)
        )
        if not has_facade_call:
            self.error(node, "G021", "while loop needs a facade call or static progress")
        self.generic_visit(node)


def check_program(
    source: str,
    *,
    self_attrs: Iterable[str] | None = None,
    max_lines: int = 400,
    max_chars: int = 20_000,
    max_blocks: int = 30,
) -> GateResult:
    """Validate generated source without executing it."""

    errors: list[GateError] = []
    if not isinstance(source, str):
        return GateResult(False, [GateError(1, 0, "G000", "source must be text")])
    if len(source) > max_chars:
        errors.append(GateError(1, 0, "G030", "source exceeds character limit"))
    if source.count("\n") + 1 > max_lines:
        errors.append(GateError(max_lines + 1, 0, "G031", "source exceeds line limit"))
    try:
        tree = ast.parse(source, filename="<fede-program>")
    except SyntaxError as exc:
        errors.append(
            GateError(exc.lineno or 1, exc.offset or 0, "G000", f"syntax error: {exc.msg}")
        )
        return GateResult(False, errors)

    blocks = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("block_")
    ]
    if len(blocks) > max_blocks:
        errors.append(GateError(blocks[max_blocks].lineno, 0, "G032", "too many block functions"))
    allowed_top = (ast.Assign, ast.AnnAssign, ast.FunctionDef)
    for node in tree.body:
        if not isinstance(node, allowed_top):
            errors.append(
                GateError(
                    getattr(node, "lineno", 1), 0, "G040", "top-level statement is not allowed"
                )
            )
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(
                isinstance(target, ast.Name) and target.id == "PROGRAM" for target in targets
            ):
                errors.append(
                    GateError(
                        getattr(node, "lineno", 1),
                        0,
                        "G040",
                        "only PROGRAM may be assigned at module scope",
                    )
                )
        if isinstance(node, ast.FunctionDef) and not (
            node.name.startswith("block_") or node.name.startswith("helper_")
        ):
            errors.append(
                GateError(node.lineno, 0, "G041", "only block_* and helper_* functions are allowed")
            )
        if (
            isinstance(node, ast.FunctionDef)
            and node.name.startswith("block_")
            and len(node.args.args) != 1
        ):
            errors.append(GateError(node.lineno, 0, "G042", "block function must accept self only"))
    checker = _Checker(errors, None if self_attrs is None else set(self_attrs))
    checker.visit(tree)
    # Deleting any attribute can mutate the facade even if the name is allowed.
    for node in ast.walk(tree):
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Attribute):
                    checker.error(node, "G043", "attribute deletion is not allowed")
    # Deduplicate diagnostics generated by generic and specialised visitors.
    unique: list[GateError] = []
    seen: set[tuple[int, int, str, str]] = set()
    for error in errors:
        key = (error.line, error.column, error.rule, error.message)
        if key not in seen:
            seen.add(key)
            unique.append(error)
    return GateResult(not unique, unique)
