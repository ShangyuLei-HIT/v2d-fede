"""Numeric NumPy capabilities plus guarded attribute reads for generated code.

The AST gate remains mandatory. This is a restricted in-process API surface,
not an operating-system sandbox for arbitrary Python or native extensions.
"""

from __future__ import annotations

import ast
from types import ModuleType

import numpy as np

from .numeric_policy import (
    ARRAY_METHODS,
    ARRAY_PROPERTIES,
    DTYPE_PROPERTIES,
    FORBIDDEN_ATTRIBUTES,
    LINALG_FUNCTIONS,
    NUMPY_CONSTANTS,
    NUMPY_FUNCTIONS,
    NUMPY_TYPES,
    UFUNC_METHODS,
)
from .program import register_source

_NUMERIC_KINDS = frozenset("buifc")


def _check_value(value):
    if isinstance(value, (np.ndarray, np.generic, np.dtype)):
        dtype = value if isinstance(value, np.dtype) else value.dtype
        if dtype.kind not in _NUMERIC_KINDS or dtype.hasobject or isinstance(value, np.memmap):
            raise ValueError("only in-memory numeric NumPy values are permitted")
    elif isinstance(value, (tuple, list)):
        for item in value:
            _check_value(item)
    elif isinstance(value, dict):
        for item in value.values():
            _check_value(item)


def _numeric_call(function):
    def call(*args, **kwargs):
        _check_value(args)
        _check_value(kwargs)
        if isinstance(function, np.ufunc) and "where" in kwargs:
            outputs = kwargs.get("out")
            outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
            if not outputs or any(not isinstance(value, np.ndarray) for value in outputs):
                raise ValueError("masked ufuncs require an initialized out array")
        if function is np.pad and kwargs.get("mode", args[2] if len(args) > 2 else "constant") == "empty":
            raise ValueError("uninitialized array padding is not permitted")
        result = function(*args, **kwargs)
        _check_value(result)
        return result

    return call


class _Namespace:
    __slots__ = ("_members",)

    def __init__(self, members):
        object.__setattr__(self, "_members", dict(members))

    def __getattribute__(self, name):
        members = object.__getattribute__(self, "_members")
        if name not in members:
            raise AttributeError(f"numeric capability {name!r} is not allowed")
        return members[name]

    def __setattr__(self, name, value):
        raise AttributeError("numeric capabilities are read-only")


def safe_numpy_namespace():
    members = {name: _numeric_call(getattr(np, name)) for name in NUMPY_FUNCTIONS}
    members.update({name: getattr(np, name) for name in NUMPY_TYPES | NUMPY_CONSTANTS})
    members["linalg"] = _Namespace(
        {name: _numeric_call(getattr(np.linalg, name)) for name in LINALG_FUNCTIONS}
    )
    return _Namespace(members)


def numeric_getattr(value, name, *, facade=None, self_attrs=()):
    """Guard the *actual* receiver after aliases/containers/helper returns."""
    if name.startswith("_") or name in FORBIDDEN_ATTRIBUTES:
        raise AttributeError(f"attribute {name!r} is outside the numeric capability contract")
    if facade is not None and isinstance(value, type(facade)) and name not in self_attrs:
        raise AttributeError(f"facade attribute {name!r} is not in the capability manifest")
    if isinstance(value, _Namespace):
        return getattr(value, name)
    if isinstance(value, (np.ndarray, np.generic)):
        _check_value(value)
        if name not in ARRAY_METHODS | ARRAY_PROPERTIES:
            raise AttributeError(f"NumPy value attribute {name!r} is not allowed")
        result = getattr(value, name)
        if name in ARRAY_METHODS:
            return _numeric_call(result)
        _check_value(result)
        return result
    if isinstance(value, np.dtype):
        _check_value(value)
        if name not in DTYPE_PROPERTIES:
            raise AttributeError(f"NumPy dtype attribute {name!r} is not allowed")
    elif isinstance(value, np.ufunc):
        if name not in UFUNC_METHODS:
            raise AttributeError(f"NumPy ufunc attribute {name!r} is not allowed")
        return _numeric_call(getattr(value, name))
    elif isinstance(value, ModuleType) and value.__name__.split(".")[0] == "numpy":
        raise AttributeError("raw NumPy modules are not exposed to generated code")
    elif isinstance(value, type) and issubclass(value, np.generic):
        raise AttributeError("NumPy scalar type introspection is not allowed")
    return getattr(value, name)


class _GuardAttributes(ast.NodeTransformer):
    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        if isinstance(node.ctx, ast.Load):
            call = ast.Call(
                func=ast.Name(id="_fede_numeric_getattr", ctx=ast.Load()),
                args=[node.value, ast.Constant(node.attr)],
                keywords=[],
            )
            return ast.copy_location(call, node)
        return node


def compile_numeric_guarded(program, attempt_id):
    """Preserve original source/line numbers while guarding attribute reads."""
    filename = f"cap://{attempt_id}/program.py"
    register_source(filename, program.source)
    tree = _GuardAttributes().visit(ast.parse(program.source, filename=filename))
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec")
