"""Synthetic contract and execution-boundary checks; no provider or simulator."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.fede import aspire_retention_contract as contract

GOOD_FUNCTION = '''def classify_retention(evidence):
    if not all(evidence.get(key) is True for key in
               ("baseline_valid", "localization_valid", "identity_consistent", "fresh")):
        return "uncertain"
    if evidence["object_before"] is None or evidence["object_after"] is None:
        return "uncertain"
    g0 = np.asarray(evidence["gripper_before"]["position"])
    g1 = np.asarray(evidence["gripper_after"]["position"])
    r0 = np.asarray(evidence["gripper_before"]["rotation"])
    r1 = np.asarray(evidence["gripper_after"]["rotation"])
    p0 = np.asarray(evidence["object_before"])
    p1 = np.asarray(evidence["object_after"])
    hand_motion = float(np.linalg.norm(g1 - g0))
    feature_motion = np.linalg.norm(p1 - p0, axis=1)
    relative0 = (r0.T @ (p0 - g0).T).T
    relative1 = (r1.T @ (p1 - g1).T).T
    drift = float(np.max(np.linalg.norm(relative1 - relative0, axis=1)))
    q = evidence["qpos_after"]
    if hand_motion > .01 and float(np.max(feature_motion)) < .5 * hand_motion:
        return "lost"
    if q[0] * q[1] < 0 and abs(q[0] - q[1]) > .003 and drift < .005:
        return "held"
    return "uncertain"
'''


def source(function=GOOD_FUNCTION):
    return function + '\ndef main():\n    return classify_retention({})\nmain()\n'


def test_self_contained_classifier_passes_without_executing_controller():
    program = source() + '\nraise RuntimeError("TOP LEVEL MUST NEVER RUN")\n'
    receipt = contract.validate_retention_contract(program)
    assert receipt["passed"] and len(receipt["cases"]) == 8
    assert receipt["source_sha256"] == contract.digest(program)
    assert receipt["source_artifact_sha256"] == contract.digest(program + "\n")
    assert receipt["function_source"] == GOOD_FUNCTION.rstrip()
    assert receipt["function_sha256"] == contract.digest(receipt["function_source"])
    assert receipt["spec_sha256"] == contract.digest(contract.canonical(receipt["spec"]))
    assert receipt["suite_sha256"] == contract.digest(contract.canonical(receipt["spec"]["fixtures"]))
    for case, row in zip(receipt["spec"]["fixtures"], receipt["cases"], strict=True):
        assert row["case_sha256"] == contract.digest(contract.canonical(case))
        assert row["evidence_sha256"] == row["result"]["input_after_sha256"]
    assert receipt["physical_execution_started"] is False


@pytest.mark.parametrize("replacement,failed", [
    ('return "uncertain"', "boundary_qpos_positive_comotion"),
    ('return "held"', "missing_baseline"),
    ('''if not all(evidence.get(key) is True for key in
                  ("baseline_valid", "localization_valid", "identity_consistent", "fresh")):
        return "uncertain"
    q = evidence["qpos_after"]
    return "held" if min(abs(q[0]), abs(q[1])) >= .006 else "lost"''',
     "boundary_qpos_positive_comotion"),
    ('''if not all(evidence.get(key) is True for key in
                  ("baseline_valid", "localization_valid", "identity_consistent", "fresh")):
        return "uncertain"
    hand = np.asarray(evidence["gripper_after"]["position"]) - np.asarray(evidence["gripper_before"]["position"])
    obj = np.asarray(evidence["object_after"]) - np.asarray(evidence["object_before"])
    error = np.max(np.linalg.norm(obj - hand, axis=1))
    return "held" if np.linalg.norm(hand) > .01 and error < .035 else "uncertain"''',
     "empty_jaws_stationary_object"),
    ('''if not all(evidence.get(key) is True for key in
                  ("baseline_valid", "localization_valid", "identity_consistent", "fresh")):
        return "uncertain"
    hand = np.asarray(evidence["gripper_after"]["position"]) - np.asarray(evidence["gripper_before"]["position"])
    obj = np.asarray(evidence["object_after"]) - np.asarray(evidence["object_before"])
    motion = float(np.linalg.norm(hand))
    if motion > .01 and float(np.linalg.norm(np.mean(obj, axis=0))) < .25 * motion:
        return "lost"
    error = float(np.max(np.linalg.norm(obj - hand, axis=1)))
    return "held" if motion >= .004 and error <= .010 else "uncertain"''',
     "short_probe_stationary_object"),
])
def test_semantic_counterexamples_reject_real_failure_patterns(replacement, failed):
    receipt = contract.validate_retention_contract(source(
        "def classify_retention(evidence):\n    " + replacement + "\n"))
    assert not receipt["passed"]
    assert receipt["status"] == "synthetic_semantics_rejected"
    assert failed in [row["id"] for row in receipt["cases"] if not row["passed"]]
    if failed == "short_probe_stationary_object":
        assert [row["id"] for row in receipt["cases"] if not row["passed"]] == [failed]


@pytest.mark.parametrize("function,match", [
    ('def classify_retention(evidence=move_to_joints_arm0([])):\n    return "held"', "plain signature"),
    ('@move_to_joints_arm0\ndef classify_retention(evidence):\n    return "held"', "plain signature"),
    ('def classify_retention(evidence: move_to_joints_arm0([])):\n    return "held"', "plain signature"),
    ('def classify_retention(evidence) -> str:\n    return "held"', "plain signature"),
    ('def classify_retention(evidence):\n    return helper(evidence)', "external name|numeric builtin"),
    ('def classify_retention(evidence):\n    return "held" if THRESHOLD else "lost"', "external name"),
    ('def classify_retention(evidence):\n    return move_to_joints_arm0([])', "external name|numeric builtin"),
    ('def classify_retention(evidence):\n    import math\n    return "held"', "Import"),
    ('def classify_retention(evidence):\n    def local():\n        pass\n    return "held"', "FunctionDef"),
    ('def classify_retention(evidence):\n    evidence["fresh"] = True\n    return "held"', "mutate"),
    ('def classify_retention(evidence):\n    evidence.update({})\n    return "held"', "read-only"),
    ('def classify_retention(evidence):\n    print(evidence)\n    return "held"', "external name|numeric builtin"),
    ('def classify_retention(evidence):\n    return retention_result_sink("held")', "reserved"),
    ('def classify_retention(evidence):\n    return evidence["fn"]()', "indirect"),
    ('def classify_retention(evidence):\n    x = np.linalg.norm\n    return x([])', "numeric builtin"),
    ('def classify_retention(evidence):\n    x = np.zeros(1)\n    np.add(x, 1, out=x)\n    return "held"', "out writes"),
    ('def classify_retention(evidence):\n    np.add.at(np.zeros(1), 0, 1)\n    return "held"', "direct numeric"),
    ('def classify_retention(evidence):\n    np = evidence\n    return "held"', "shadow"),
    ('def classify_retention(evidence):\n    x = evidence\n    x += []\n    return "held"', "AugAssign"),
    ('def classify_retention(evidence):\n    np.save("BAD", np.zeros(1))\n    return "held"', "not allowed"),
    ('def classify_retention(evidence):\n    return open("BAD")', "public program"),
])
def test_execution_capabilities_and_definition_side_effects_are_rejected(function, match):
    receipt = contract.validate_retention_contract(source(function))
    assert receipt["status"] == "extraction_rejected"
    assert receipt["cases"] == []
    assert not receipt["passed"]
    assert __import__("re").search(match, receipt["error"]["message"])


@pytest.mark.parametrize("suffix", ["classify_retention = other", "def classify_retention(x):\n    pass",
    "def main(classify_retention):\n    pass", "import math as classify_retention",
    "match 1:\n    case classify_retention:\n        pass",
    "def helper(retention_result_sink):\n    pass"])
def test_controller_cannot_shadow_classifier_or_access_worker_sink(suffix):
    receipt = contract.validate_retention_contract(source() + "\n" + suffix)
    assert receipt["status"] == "extraction_rejected"


def test_unused_classifier_is_rejected_but_direct_call_check_is_explicitly_not_reachability():
    assert not contract.validate_retention_contract(GOOD_FUNCTION)["passed"]
    extracted, metadata = contract.extract_function(GOOD_FUNCTION + '\nif False:\n    classify_retention({})\n')
    assert extracted and len(metadata["external_direct_calls"]) == 1
    assert any("reachability" in row for row in contract.contract_spec()["limitations"])


def test_runtime_guards_reject_object_dtype_and_bad_result_enum():
    for body in ['np.asarray([1], dtype="O")\n    return "held"', 'return ["held"]']:
        result = contract._run_case("def classify_retention(evidence):\n    " + body,
                                    contract.fixture_cases()[-1]["evidence"])
        assert result["program_ok"] is False
        assert result["returned"] is None


def test_unbounded_loop_is_terminated_in_separate_process():
    result = contract._run_case('def classify_retention(evidence):\n    while True:\n        pass', {})
    assert result["failure_kind"] in {"resource_limit", "wall_timeout"}
    assert result["program_ok"] is False


def test_resource_exhaustion_cannot_allocate_unbounded_array():
    result = contract._run_case('def classify_retention(evidence):\n    x = np.ones(1000000000)\n    return "held"', {})
    assert result["program_ok"] is False
    assert result.get("failure_kind") == "resource_limit" or result["error"]["type"] == "MemoryError"


def test_generated_oversized_exception_is_bounded_policy_rejection_not_infrastructure():
    result = contract._run_case('def classify_retention(evidence):\n    raise ValueError("x" * 70000)', {})
    assert result["program_ok"] is False
    assert len(contract.canonical(result)) < contract.LIMITS["worker_output_bytes"]
    assert result["error"]["message"] == "x" * 2000
    assert result["error"]["message_characters"] == 70000
    assert result["error"]["message_sha256"] == contract.digest("x" * 70000)
    assert result["error"]["message_truncated"] is True


def test_worker_protocol_failure_aborts_instead_of_becoming_model_failure(monkeypatch):
    monkeypatch.setattr(contract.subprocess, "run", lambda *a, **k:
                        SimpleNamespace(returncode=1, stdout="", stderr="fixture worker startup error"))
    with pytest.raises(RuntimeError, match="infrastructure"):
        contract.validate_retention_contract(source())


def test_worker_has_no_provider_environment_and_receipt_mismatch_aborts(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-secret-must-not-leak")
    def run(command, **kwargs):
        assert "-I" in command and "-B" in command
        assert "DEEPSEEK_API_KEY" not in kwargs["env"]
        assert set(kwargs["env"]) == {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"}
        assert "function_source" in json.loads(kwargs["input"])
        return SimpleNamespace(returncode=0, stdout='{"worker_schema":"wrong"}', stderr="")
    monkeypatch.setattr(contract.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="receipt mismatch"):
        contract._run_case(GOOD_FUNCTION, {})


@pytest.mark.parametrize("value", [True, None, {}, {"enabled": 1}, {"enabled": True, "cases": []}])
def test_config_is_explicit_and_cannot_override_fixtures(value):
    with pytest.raises(ValueError, match="boolean enabled"):
        contract.enabled({"retention_contract": value})


def test_default_and_disabled_are_off_and_spec_return_is_not_shared():
    assert not contract.enabled(None)
    assert not contract.enabled({})
    assert not contract.enabled({"retention_contract": {"enabled": False}})
    assert contract.enabled({"retention_contract": {"enabled": True}})
    spec = contract.contract_spec()
    original = copy.deepcopy(spec)
    spec["fixtures"][0]["evidence"]["gripper_before"]["position"][0] = 999
    assert contract.contract_spec() == original
    assert not Path("BAD").exists()
