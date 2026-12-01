"""Conservative policy comparison; fixtures are parsed, never executed."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest

from tools.fede.aspire_policy_fingerprint import normalize_policy


def fingerprint(source):
    return normalize_policy(source)["fingerprint"]


def exact(source):
    dumped = ast.dump(ast.parse(source), include_attributes=False)
    return "sha256:" + hashlib.sha256(dumped.encode()).hexdigest()


def test_dead_definitions_and_safe_definition_order_do_not_change_policy():
    first = """import numpy as np
def helper(x=8):
    return x + 1
def dead():
    impossible_side_effect()
def main():
    return helper()
print(main())
"""
    second = """import numpy as np
def main():
    return helper()
def helper(x=8):
    return x + 1
print(main())
"""
    before, after = normalize_policy(first), normalize_policy(second)
    assert before["exact_ast_fingerprint"] != after["exact_ast_fingerprint"]
    assert before["fingerprint"] == after["fingerprint"]
    assert before["normalization"]["removed_unreachable_functions"] == ["dead"]
    assert before["normalization"]["normalized_function_order"] == ["helper", "main"]
    assert before["normalization"]["source_executed"] is False


@pytest.mark.parametrize("change", [
    ("x > 0.05", "x > 0.06"), ("move(0.2)", "move(0.3)"),
    ("read(); move(0.2)", "move(0.2); read()"), ("limit=3", "limit=4"),
])
def test_reachable_threshold_target_order_and_default_changes_remain_distinct(change):
    source = """def main(x, limit=3):
    if x > 0.05:
        read(); move(0.2)
    return limit
main(0.1)
"""
    assert change[0] in source
    assert fingerprint(source) != fingerprint(source.replace(*change))


@pytest.mark.parametrize("source", [
    "def dead(x=effect()):\n    pass\nprint(1)\n",
    "def dead(*, x=effect()):\n    pass\nprint(1)\n",
    "def dead(x=[]):\n    pass\nprint(1)\n",
    "def dead(x={}):\n    pass\nprint(1)\n",
    "@decorate\ndef dead():\n    pass\nprint(1)\n",
    "def dead(x: effect()):\n    pass\nprint(1)\n",
    "def dead() -> int:\n    pass\nprint(1)\n",
    "def f():\n    return 1\ndef f():\n    return 2\nf()\n",
    "def f():\n    return 1\ndef g(x=f):\n    return x()\ng()\n",
    "def __getattr__(name):\n    return 1\nprint(1)\n",
    "async def dead():\n    pass\nprint(1)\n",
    "class Dead:\n    print(1)\nprint(2)\n",
])
def test_definition_time_effects_and_unsafe_declarations_fall_back_exactly(source):
    result = normalize_policy(source)
    assert result["normalization"]["mode"] == "exact_ast"
    assert result["normalization"]["fallback_reasons"]
    assert result["fingerprint"] == exact(source)
    assert result["normalization"]["removed_unreachable_functions"] == []


def test_unused_definition_with_side_effectful_default_cannot_match_its_removal():
    assert fingerprint("def dead(x=effect()):\n    pass\nprint(1)\n") != fingerprint("print(1)\n")


@pytest.mark.parametrize("source", [
    "f()\ndef f():\n    pass\n",
    "def f():\n    pass\nf()\ndef dead():\n    pass\n",
    "def f():\n    pass\nimport numpy as np\nf()\n",
    "value = 1\ndef f():\n    return value\nf()\n",
    "if True:\n    def f():\n        pass\nf()\n",
])
def test_definitions_after_execution_or_interleaved_imports_preserve_exact_order(source):
    result = normalize_policy(source)
    assert result["normalization"]["mode"] == "exact_ast"
    assert result["fingerprint"] == exact(source)


def test_definition_before_call_is_not_merged_with_call_before_definition():
    assert fingerprint("def f():\n    pass\nf()\n") != fingerprint("f()\ndef f():\n    pass\n")


@pytest.mark.parametrize("source", [
    "def dead():\n    pass\nprint(globals())\n",
    "def dead():\n    pass\nget = globals\nget()\n",
    "from builtins import globals as g\ndef dead():\n    pass\ng()\n",
    "import opaque\ndef dead():\n    pass\nopaque.observe()\n",
    "from numpy import *\ndef dead():\n    pass\nprint(1)\n",
    "def f():\n    pass\nprint(f.__code__)\n",
    "def f():\n    global other\n    other = 1\nf()\n",
    "import numpy as f\ndef f():\n    pass\nprint(1)\n",
])
def test_reflection_and_unknown_namespace_binding_fall_back(source):
    result = normalize_policy(source)
    assert result["normalization"]["mode"] == "exact_ast"
    assert result["fingerprint"] == exact(source)


@pytest.mark.parametrize("main", ["del helper", "helper += 1", "alias = helper; alias()"])
def test_reference_roots_include_delete_store_and_first_class_function_values(main):
    result = normalize_policy("def helper():\n    return 1\n" + main + "\n")
    assert result["normalization"]["retained_functions"] == ["helper"]
    assert result["normalization"]["removed_unreachable_functions"] == []


def test_nested_and_lambda_references_retain_transitive_dependencies():
    source = """def helper():
    return 1
def main():
    def nested():
        return helper
    callback = lambda: nested()()
    return callback()
main()
"""
    result = normalize_policy(source)
    assert result["normalization"]["mode"] == "safe_prefix_reachability"
    assert result["normalization"]["retained_functions"] == ["helper", "main"]


def test_reachable_recursive_closure_and_unreachable_cycle():
    definitions = "def a():\n    return b()\ndef b():\n    return a()\n"
    result = normalize_policy(definitions + "a()\n")
    assert result["normalization"]["retained_functions"] == ["a", "b"]
    result = normalize_policy(definitions + "print(1)\n")
    assert result["normalization"]["removed_unreachable_functions"] == ["a", "b"]
    assert result["fingerprint"] == fingerprint("print(1)\n")


def test_imports_and_main_statement_order_are_never_sorted():
    source = "import math\nimport numpy as np\ndef f():\n    return 1\nf()\n"
    assert fingerprint(source) != fingerprint(source.replace("import math\nimport numpy as np",
                                                               "import numpy as np\nimport math"))
    assert fingerprint("first(); second()") != fingerprint("second(); first()")


def test_comments_and_formatting_do_not_change_existing_ast_semantics():
    assert fingerprint("print(1)\n") == fingerprint("# text\nprint( 1 ) # ignored\n")
    with pytest.raises(SyntaxError):
        normalize_policy("def broken(:")
    with pytest.raises(TypeError):
        normalize_policy(None)


def test_original_source_is_never_executed():
    result = normalize_policy("raise RuntimeError('never execute policy during comparison')\n")
    assert result["normalization"]["source_executed"] is False


def test_real_open_repair_revisions_collapse_only_the_dead_definition_change():
    root = Path(__file__).resolve().parents[2] / "runs/fede/aspire_handover_open_repair_20261023/revisions"
    paths = [root / identity / "program.py" for identity in (
        "r001_8f5a30edf203", "r002_6e18181fa0ef", "r003_71dde128ae92")]
    if not all(path.is_file() for path in paths):
        pytest.skip("optional immutable local public source fixtures are unavailable")
    first, second, third = [normalize_policy(path.read_text()) for path in paths]
    assert first["exact_ast_fingerprint"] != second["exact_ast_fingerprint"]
    assert first["fingerprint"] == second["fingerprint"]
    assert first["normalization"]["removed_unreachable_functions"] == ["detect_hammer"]
    assert second["normalization"]["removed_unreachable_functions"] == []
    assert third["fingerprint"] != second["fingerprint"]
