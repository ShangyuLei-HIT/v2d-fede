"""Opt-in synthetic retention semantics, executed without the generated controller.

This is a capability-restricted numeric subprocess, not an OS sandbox for arbitrary
Python. Passing these examples does not establish contact, identity, perception
quality, reachability, or that every controller branch consumes the classifier.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "fede.aspire.retention-contract.v1"
FUNCTION = "classify_retention"
RESERVED = frozenset({"retention_fixture_input", "retention_result_sink"})
BUILTINS = frozenset({"abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
    "len", "list", "max", "min", "range", "reversed", "round", "set", "sorted", "str",
    "sum", "tuple", "zip", "isinstance", "ValueError", "TypeError", "RuntimeError"})
READ_METHODS = frozenset({"get", "keys", "values", "items", "copy", "astype", "reshape",
    "ravel", "flatten", "transpose", "squeeze", "sum", "mean", "min", "max", "all",
    "any", "item", "tolist", "dot"})
LIMITS = {"wall_seconds_per_case": 5, "cpu_seconds_per_case": 2,
          "address_space_bytes": 1024 * 1024 * 1024, "file_bytes": 0,
          "core_bytes": 0, "worker_output_bytes": 65536}
LIMITATIONS = [
    "Synthetic operating-contract examples, not native contact truth or a success scorer.",
    ("Controller-supplied identity, freshness and validity flags are not certified here; "
     "construct them from fresh paired public observations of corresponding features."),
    ("Only the extracted function is executed; original top-level statements, helpers, "
     "main and robot tools are never executed by this preflight."),
    ("An external direct-call AST check excludes an entirely unused helper but does not "
     "prove reachability, all-path usage, or that the controller acts on its answer."),
    ("AST and numeric capability restrictions plus process/resource isolation are not "
     "an OS sandbox for arbitrary Python or native extensions."),
]


def digest(value):
    data = value if isinstance(value, bytes) else value.encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def enabled(method):
    if not isinstance(method, dict) or "retention_contract" not in method:
        return False
    value = method["retention_contract"]
    if (not isinstance(value, dict) or set(value) != {"enabled"}
            or type(value["enabled"]) is not bool):
        raise ValueError("method.retention_contract must contain only boolean enabled")
    return value["enabled"]


def fixture_cases():
    """Idealized paired public measurements; no native state or asset is consulted."""
    rotation = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    evidence = {
        "baseline_valid": True, "localization_valid": True,
        "identity_consistent": True, "fresh": True, "frame_reference": "robot0_base",
        "observation_id_before": 100, "observation_id_after": 120,
        "gripper_before": {"position": [0., 0., 0.], "rotation": rotation},
        "gripper_after": {"position": [0., 0., .02], "rotation": rotation},
        "feature_ids": ["same_visible_head_feature", "same_visible_handle_feature"],
        "object_before": [[.01, 0., 0.], [.04, 0., 0.]],
        "object_after": [[.01, 0., .018], [.04, 0., .018]],
        "qpos_before": [.0058969678, -.0072222635],
        "qpos_after": [.0058969678, -.0072222635],
    }
    rows = []
    def add(name, changes, allowed, reason):
        value = copy.deepcopy(evidence)
        value.update(changes)
        rows.append({"id": name, "evidence": value, "allowed_results": allowed,
                     "reason": reason})
    add("missing_baseline", {"baseline_valid": False, "object_before": None},
        ["uncertain"], "A missing baseline cannot be initialized and declared held in one check.")
    add("missing_localization", {"localization_valid": False, "object_after": None},
        ["uncertain"], "Missing object measurements do not establish retention.")
    add("identity_mismatch", {"identity_consistent": False}, ["uncertain"],
        "Whole-object and handle/head feature substitutions are not paired correspondences.")
    add("stale_pair", {"fresh": False, "observation_id_after": 100}, ["uncertain"],
        "Repeated frame data cannot validate the observed gripper motion.")
    add("empty_jaws_stationary_object", {
        "object_after": copy.deepcopy(evidence["object_before"]),
        "qpos_before": [.0005, -.0005], "qpos_after": [.0005, -.0005]},
        ["uncertain", "lost"], "The hand moves 20 mm while the same observed object stays "
        "stationary. A 20 mm relative error below a 35 mm absolute tolerance is not positive "
        "co-motion; near-empty jaws plus hand motion must never establish held.")
    add("boundary_qpos_positive_comotion", {}, ["held"],
        "Ideal fresh matched features move 18 mm with a 20 mm hand translation; both "
        "relative-feature drifts are 2 mm, opposed nonzero jaws have 13.119 mm gap, and one "
        "finger is 0.103 mm below 6 mm. Under this synthetic operating contract this is "
        "held, so a pure qpos hard gate or constant uncertain answer does not pass.")
    add("short_probe_stationary_object", {
        "gripper_after": {"position": [0., 0., .005], "rotation": rotation},
        "object_after": copy.deepcopy(evidence["object_before"])},
        ["uncertain", "lost"], "The same stationary-object counterexample at a 5 mm "
        "measured hand translation, with exactly the same jaws as the paired short "
        "positive case. Fixed 10/12 mm error bounds and a stillness check "
        "enabled only above 10 mm cannot establish positive retention here.")
    add("short_probe_positive_comotion", {
        "gripper_after": {"position": [0., 0., .005], "rotation": rotation},
        "object_after": [[.01, 0., .0045], [.04, 0., .0045]]}, ["held"],
        "Ideal fresh matched features move 4.5 mm with a 5 mm hand translation; both "
        "relative drifts are 0.5 mm with the same opposed nonzero jaws. This is held "
        "under the synthetic operating contract; rejecting every shorter probe is "
        "not a repair of the stationary-object false acceptance.")
    return rows


def contract_spec():
    return {
        "schema": SCHEMA, "function": "classify_retention(evidence)",
        "returns": ["held", "uncertain", "lost"],
        "allowed_builtin_calls": sorted(BUILTINS),
        "allowed_read_only_receiver_methods": sorted(READ_METHODS),
        "reserved_worker_names_forbidden_in_entire_source": sorted(RESERVED),
        "evidence_schema": {
            "baseline_valid/localization_valid/identity_consistent/fresh": "booleans; "
                "must come from public measurement validity, not desired target state",
            "frame_reference": "robot0_base; one common world frame for all positions",
            "observation_id_before/observation_id_after": "integer caller observation sequence IDs allocated only "
                "after separate fresh get_observation calls, before < after; these are not "
                "native simulation steps or recorder-only timestamps. The synthetic 100/120 "
                "IDs label paired observations, not a claim that 20 native steps elapsed",
            "gripper_before/gripper_after": "objects with position [x,y,z] in meters and "
                "rotation 3x3 local-to-world; same observed gripper reference at both times",
            "feature_ids": "at least two corresponding public visible feature identities; "
                "same ordered features before/after, not interchangeable semantic prompts",
            "object_before/object_after": "paired Nx3 public visible feature estimates in "
                "meters in frame_reference, or null when missing; never simulator object state",
            "qpos_before/qpos_after": "two observed signed finger joints in meters",
        },
        "rules": [
            ("Define exactly one top-level self-contained def classify_retention(evidence), "
            "one positional argument, no annotations/defaults/decorators, no nested functions, "
            "imports, globals, controller helpers or constants. np, math and numeric builtins "
            "are supplied by preflight; the complete controller must include public top-level "
            "import numpy as np / import math for names it uses in native execution. Read the "
            "input without mutation; do not print or call robot tools."),
            ("Use only local variables and read-only numeric operations; no attribute/subscript "
            "writes, augmented assignment, indirect callable aliases or out= operations. "
            "Read-only dict get/items/keys/values and numeric array methods are allowed."),
            ("The controller must directly call and consume this classifier wherever retention "
            "controls transport, recovery and release. A parallel hedged/held hard gate must "
            "not override uncertain/lost. Tentative evidence may allow a bounded closed-jaw "
            "probe; uncertain alone does not authorize open or unbounded transport."),
            ("Require paired fresh corresponding feature evidence for positive retention; "
            "compare actual object co-motion with actual gripper motion and rotation-compensated "
            "relative features R.T @ (object_point - gripper_position). Hand motion alone or a "
            "large absolute tolerance exceeding the probe size is insufficient."),
            ("Keep contact/gap thresholds as evidence. Do not make a warning boundary alone "
            "prove held or lost; absent/invalid/identity-mismatched measurements are uncertain. "
            "Receiver support and table support are separate public checks, not classifier outputs."),
        ],
        "fixtures": fixture_cases(), "execution_limits": dict(LIMITS),
        "limitations": list(LIMITATIONS),
    }


def extract_function(source):
    """Validate without evaluating defaults, decorators or any controller statements."""
    from tools.fede.aspire_native_worker import check_source

    tree = check_source(source)
    definitions = [node for node in tree.body
                   if isinstance(node, ast.FunctionDef) and node.name == FUNCTION]
    if len(definitions) != 1:
        raise ValueError("retention contract needs exactly one top-level classify_retention")
    function = definitions[0]
    args = function.args
    if (function.decorator_list or function.returns or getattr(function, "type_params", [])
            or len(args.args) != 1 or args.args[0].arg != "evidence" or args.args[0].annotation
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or args.defaults or args.kw_defaults or function.type_comment):
        raise ValueError("retention classifier must have the plain signature classify_retention(evidence)")
    inside = {id(node) for node in ast.walk(function)}
    calls = []
    for node in ast.walk(tree):
        names = [getattr(node, key, None) for key in ("id", "arg", "name", "asname", "attr")]
        if any(name in RESERVED for name in names if isinstance(name, str)):
            raise ValueError("source references a reserved retention worker capability")
        if ((isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
             and node.id == FUNCTION) or (isinstance(node, ast.arg) and node.arg == FUNCTION)
                or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == FUNCTION and node is not function)
                or (isinstance(node, ast.alias) and (node.asname or node.name) == FUNCTION)
                or (isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name == FUNCTION)
                or (isinstance(node, ast.MatchMapping) and node.rest == FUNCTION)):
            raise ValueError("source must not rebind classify_retention")
        if (id(node) not in inside and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == FUNCTION):
            calls.append({"line": node.lineno, "column": node.col_offset})
    if not calls:
        raise ValueError("retention classifier requires an external direct call in the controller")
    locals_ = {"evidence"} | {node.id for node in ast.walk(function)
                            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    locals_.update(node.name for node in ast.walk(function)
                   if isinstance(node, ast.ExceptHandler) and node.name)
    forbidden = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.Import,
        ast.ImportFrom, ast.With, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom,
        ast.Global, ast.Nonlocal, ast.Delete, ast.AugAssign, ast.NamedExpr, ast.AnnAssign,
        ast.Match)
    for node in ast.walk(function):
        if node is function:
            continue
        if isinstance(node, forbidden):
            raise ValueError(f"{type(node).__name__} is outside the pure retention function")  # noqa: TRY004 -- source contract rejection
        if isinstance(node, ast.ExceptHandler) and node.name in BUILTINS | {"np", "math"}:
            raise ValueError("retention function may not shadow numeric capabilities")
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store) and node.id in BUILTINS | {"np", "math"}:
                raise ValueError("retention function may not shadow numeric capabilities")
            if isinstance(node.ctx, ast.Load) and node.id not in locals_ | BUILTINS | {"np", "math"}:
                raise ValueError(f"retention function depends on external name {node.id!r}")
        if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            raise ValueError("retention function must not mutate inputs or attributes")  # noqa: TRY004 -- source contract rejection
        if isinstance(node, ast.Call):
            if any(item.arg is None or item.arg == "out" for item in node.keywords):
                raise ValueError("retention calls disallow expanded keywords and out writes")
            target = node.func
            if isinstance(target, ast.Name):
                if target.id not in BUILTINS:
                    raise ValueError("retention function permits only direct numeric builtin calls")
            elif isinstance(target, ast.Attribute):
                root = target
                attributes = []
                while isinstance(root, ast.Attribute):
                    attributes.append(root.attr)
                    root = root.value
                numeric_module = isinstance(root, ast.Name) and root.id in {"np", "math"}
                if numeric_module and not (len(attributes) == 1 or
                        (root.id == "np" and len(attributes) == 2 and attributes[1] == "linalg")):
                    raise ValueError("retention function permits only direct numeric module methods")
                if not numeric_module and target.attr not in READ_METHODS:
                    raise ValueError("retention function permits only read-only numeric/dict methods")
            else:
                raise ValueError("retention function forbids indirect callable expressions")  # noqa: TRY004 -- source contract rejection
    extracted = ast.get_source_segment(source, function)
    return extracted, {"line_start": function.lineno, "line_end": function.end_lineno,
                       "external_direct_calls": calls}


def _worker(payload):
    """Trusted worker: no original controller text or robot capability is supplied."""
    import resource

    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    # Load numeric dependencies before bounding the process virtual address space.
    from fede_runtime.safe_numpy import safe_numpy_namespace
    from tools.fede.aspire_native_worker import execute_public
    safe_numpy_namespace()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (LIMITS["cpu_seconds_per_case"],) * 2)
    resource.setrlimit(resource.RLIMIT_AS, (LIMITS["address_space_bytes"],) * 2)
    evidence = copy.deepcopy(payload["evidence"])
    before = digest(canonical(evidence))
    values = []
    def sink(value):
        if type(value) is not str or value not in {"held", "uncertain", "lost"}:
            raise ValueError("retention classifier must return held, uncertain or lost as str")
        values.append(value)
    source = payload["function_source"] + "\nretention_result_sink(classify_retention(retention_fixture_input))\n"
    result = execute_public(source, {"math": math, "retention_fixture_input": evidence,
                                     "retention_result_sink": sink})
    error = result["error"]
    if error is not None:
        message = error["message"]
        error = {"type": error["type"], "message": message[:2000],
                 "message_sha256": digest(message), "message_characters": len(message),
                 "message_truncated": len(message) > 2000}
    return {"worker_schema": SCHEMA, "function_sha256": digest(payload["function_source"]),
            "input_sha256": before, "input_after_sha256": digest(canonical(evidence)),
            "program_ok": result["program_ok"], "error": error,
            "returned": values[0] if len(values) == 1 else None,
            "result_count": len(values), "stdout_empty": not result["stdout"],
            "execution_boundary": "extracted function only; no robot capabilities"}


def _run_case(function_source, evidence):
    payload = canonical({"function_source": function_source, "evidence": evidence})
    environment = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker"]
    try:
        completed = subprocess.run(command, input=payload, capture_output=True, text=True,
            timeout=LIMITS["wall_seconds_per_case"], env=environment, cwd=ROOT, check=False)
    except subprocess.TimeoutExpired:
        return {"program_ok": False, "failure_kind": "wall_timeout", "returned": None}
    if completed.returncode in (-signal.SIGKILL, -signal.SIGXCPU):
        return {"program_ok": False, "failure_kind": "resource_limit",
                "returncode": completed.returncode, "returned": None}
    if completed.returncode != 0:
        raise RuntimeError("retention worker infrastructure failed before a valid receipt: "
                           + completed.stderr[-2000:])
    if len(completed.stdout.encode()) > LIMITS["worker_output_bytes"]:
        raise RuntimeError("retention worker output exceeded protocol size")
    try:
        result = json.loads(completed.stdout)
    except (ValueError, TypeError) as exc:
        raise RuntimeError("retention worker returned malformed protocol output") from exc
    if (not isinstance(result, dict) or result.get("worker_schema") != SCHEMA
            or result.get("function_sha256") != digest(function_source)
            or result.get("input_sha256") != digest(canonical(evidence))
            or type(result.get("program_ok")) is not bool
            or type(result.get("result_count")) is not int or result["result_count"] not in (0, 1)
            or type(result.get("stdout_empty")) is not bool
            or not isinstance(result.get("input_after_sha256"), str)
            or result.get("returned") not in (None, "held", "uncertain", "lost")
            or (result.get("error") is not None and not isinstance(result["error"], dict))):
        raise RuntimeError("retention worker source/input receipt mismatch")
    return result


def validate_retention_contract(source):
    """Return hash-bound pass/reject evidence; infrastructure errors propagate."""
    spec = contract_spec()
    receipt = {
        "schema": SCHEMA, "source_sha256": digest(source),
        "source_artifact_sha256": digest(source + "\n"),
        "spec_sha256": digest(canonical(spec)), "suite_sha256": digest(canonical(spec["fixtures"])),
        "spec": spec, "execution_limits": dict(LIMITS), "limitations": list(LIMITATIONS),
        "passed": False, "physical_execution_started": False, "cases": [],
    }
    try:
        function_source, extraction = extract_function(source)
    except (SyntaxError, ValueError, AttributeError) as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
        receipt["status"] = "extraction_rejected"
        return receipt
    receipt.update(function_source=function_source, function_sha256=digest(function_source),
                   extraction=extraction)
    for case in spec["fixtures"]:
        result = _run_case(function_source, copy.deepcopy(case["evidence"]))
        passed = (result.get("program_ok") is True and result.get("result_count") == 1
                  and result.get("stdout_empty") is True
                  and result.get("input_after_sha256") == result.get("input_sha256")
                  and result.get("returned") in case["allowed_results"])
        receipt["cases"].append({"id": case["id"], "case_sha256": digest(canonical(case)),
            "evidence_sha256": digest(canonical(case["evidence"])),
            "allowed_results": case["allowed_results"], "passed": passed, "result": result})
    receipt["passed"] = all(row["passed"] for row in receipt["cases"])
    receipt["status"] = "passed" if receipt["passed"] else "synthetic_semantics_rejected"
    return receipt


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("this module only exposes its private --worker protocol")
    print(canonical(_worker(json.load(sys.stdin))))
