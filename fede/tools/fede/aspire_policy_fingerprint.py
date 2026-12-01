"""Conservative structural fingerprints for guarded public-API policy programs.

No source is executed, rewritten on disk, or classified as successful. Under the
worker's fixed public API (which does not inspect policy globals), an initial
block of side-effect-free function declarations can be sorted and unreferenced
declarations removed. Executable statements and retained bodies stay unchanged.

This is not a general Python equivalence proof. Unknown imports, namespace/code
reflection, definition-time effects and uncertain declaration order fall back to
the exact AST fingerprint. The caller must still apply the existing source guard
and compare only executions with matching runtime/perception provenance.
"""
from __future__ import annotations

import ast
import hashlib

ALGORITHM = "fede.aspire.safe_declaration_prefix.v1"
_SAFE_IMPORT_ROOTS = frozenset({"math", "numpy"})
_REFLECTION_NAMES = frozenset({
    "globals", "locals", "vars", "dir", "eval", "exec", "compile", "__import__",
    "getattr", "setattr", "delattr", "hasattr", "id", "hash", "repr",
    "inspect", "sys", "gc", "builtins", "importlib", "pickle", "marshal",
})


def _dump(tree: ast.AST) -> str:
    return ast.dump(tree, include_attributes=False)


def _fingerprint(tree: ast.AST) -> str:
    return "sha256:" + hashlib.sha256(_dump(tree).encode()).hexdigest()


def _names(tree: ast.AST) -> set[str]:
    # Include Store and Del as well as Load: `del helper` still needs its binding.
    # Traversing nested scopes over-retains shadowed names; it cannot erase a
    # reference merely because its binding was difficult to resolve statically.
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _literal_default(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) in {type(None), bool, int, float, complex, str, bytes}
    if isinstance(node, ast.Tuple):
        return all(_literal_default(element) for element in node.elts)
    return (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) in {int, float, complex})


def _definition_risks(node: ast.FunctionDef) -> list[str]:
    reasons = []
    if node.name.startswith("__"):
        reasons.append("special_function_binding:" + node.name)
    if node.decorator_list:
        reasons.append("decorated_function:" + node.name)
    arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    arguments += [arg for arg in (node.args.vararg, node.args.kwarg) if arg is not None]
    if node.returns is not None or any(arg.annotation is not None for arg in arguments):
        reasons.append("annotated_function:" + node.name)
    if getattr(node, "type_params", []):
        reasons.append("generic_function_type_parameters:" + node.name)
    defaults = [*node.args.defaults, *[value for value in node.args.kw_defaults if value is not None]]
    if not all(_literal_default(value) for value in defaults):
        reasons.append("nonliteral_or_mutable_default:" + node.name)
    return reasons


def _safe_import(node: ast.Import | ast.ImportFrom) -> bool:
    if isinstance(node, ast.ImportFrom):
        return (node.level == 0 and node.module is not None
                and node.module.split(".")[0] in _SAFE_IMPORT_ROOTS
                and all(alias.name != "*" for alias in node.names))
    return all(alias.name.split(".")[0] in _SAFE_IMPORT_ROOTS for alias in node.names)


def normalize_policy(source: str) -> dict:
    """Return a hash plus an auditable normalization record; never execute code.

    Syntax errors propagate. All conservative fallbacks retain the exact original
    AST (apart from the source locations/comments already ignored by AST dumps).
    Literal immutable defaults such as ``n_steps=8`` are allowed; defaults that
    call functions, reference other declarations or allocate mutable values are
    not normalized, even if their function appears unused.
    """
    if not isinstance(source, str):
        raise TypeError("policy source must be a string")
    tree = ast.parse(source)
    exact = _fingerprint(tree)
    docstring, imports, declarations, main = [], [], [], []
    reasons = []
    body = list(tree.body)
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        docstring.append(body.pop(0))
    phase = "imports"
    for node in body:
        if phase == "imports" and isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif phase != "main" and isinstance(node, ast.FunctionDef):
            phase = "definitions"
            declarations.append(node)
        else:
            phase = "main"
            main.append(node)
    allowed_import_ids = {id(node) for node in imports}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if id(node) not in allowed_import_ids:
                reasons.append("import_outside_initial_import_block")
            elif not _safe_import(node):
                reasons.append("unknown_relative_or_star_import")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)):
            reasons.append("unsupported_dynamic_scope:" + type(node).__name__)
        elif isinstance(node, ast.Name) and (node.id in _REFLECTION_NAMES or node.id.startswith("__")):
            reasons.append("namespace_or_identity_reflection:" + node.id)
        elif isinstance(node, ast.Attribute) and (
                node.attr in _REFLECTION_NAMES or node.attr.startswith("_")):
            reasons.append("reflective_or_private_attribute:" + node.attr)
    if any(isinstance(node, ast.FunctionDef) for statement in main for node in ast.walk(statement)):
        reasons.append("function_definition_after_executable_statement")
    names = [node.name for node in declarations]
    if len(names) != len(set(names)):
        reasons.append("duplicate_top_level_function_name")
    imported = {alias.asname or alias.name.split(".")[0] for node in imports for alias in node.names}
    if set(names).intersection(imported):
        reasons.append("function_name_rebinds_import")
    if imported.intersection(_REFLECTION_NAMES):
        reasons.append("reflective_import_binding")
    for node in declarations:
        reasons.extend(_definition_risks(node))

    normalized = tree
    retained, removed, roots = list(names), [], []
    if not reasons:
        functions = {node.name: node for node in declarations}
        main_names = set().union(*(_names(node) for node in main)) if main else set()
        reachable = set(functions).intersection(main_names)
        roots = sorted(reachable)
        pending = list(reachable)
        while pending:
            name = pending.pop()
            dependencies = _names(functions[name]).intersection(functions) - reachable
            reachable.update(dependencies)
            pending.extend(dependencies)
        retained = sorted(reachable)
        removed = sorted(set(functions) - reachable)
        normalized = ast.Module(body=[*docstring, *imports,
                                      *[functions[name] for name in retained], *main],
                                type_ignores=tree.type_ignores)
    fingerprint = _fingerprint(normalized)
    return {"fingerprint": fingerprint, "exact_ast_fingerprint": exact,
            "normalization": {
                "algorithm": ALGORITHM,
                "mode": "exact_ast" if reasons else "safe_prefix_reachability",
                "applied": fingerprint != exact,
                "fallback_reasons": sorted(set(reasons)),
                "root_function_references": roots,
                "removed_unreachable_functions": removed,
                "retained_functions": retained,
                "original_function_order": names,
                "normalized_function_order": retained if not reasons else names,
                "executable_statement_order_preserved": True,
                "retained_function_bodies_unchanged": True,
                "source_executed": False,
                "scope": "guarded policy with fixed nonreflective public API; not general Python equivalence",
            }}
