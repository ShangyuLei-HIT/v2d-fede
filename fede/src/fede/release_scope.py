"""Preregistered release applicability and one-use sealed qualification panels.

ASPIRE may deploy a frozen program over explicitly registered new reset seeds.
The task/configuration/asset/action/grader/information/runtime/budget pins remain
fixed. EAL keeps its exact frozen manifest matrix. Qualification outcomes never
enter the task-local repair context; a queried panel cannot qualify a new release
as unseen again under another plan identifier.
"""
from __future__ import annotations

import copy
from pathlib import Path

from fede.rsi.round_archive import digest, native_fields, read, write_bytes_once, write_once

PIN_NAMES = ("action_contract", "information_contract", "grader", "runtime", "budget")


def _identifier(value):
    if not isinstance(value, str) or not value or value in {".", ".."} or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in value):
        raise ValueError("invalid release scope identifier")
    return value


def _seeds(values):
    values = list(values)
    if not values or any(type(seed) is not int or seed < 0 for seed in values) or len(set(values)) != len(values):
        raise ValueError("scope requires unique nonnegative reset seeds")
    return values


def _pins(config):
    return {name: digest(config["contracts"][name]) for name in PIN_NAMES}


def _case_axes_match(config, plan):
    return (config.get("backend") == plan["backend"] and config.get("task") == plan["task"]
            and all(all(case.get(name) == value for name, value in plan["case_axes"].items())
                    for case in config["cases"]))


def _new_cases(base, seeds, label):
    result = []
    for index, seed in enumerate(seeds):
        case = {key: copy.deepcopy(value) for key, value in base.items() if key not in {"case_hash", "case_index"}}
        case.update(case_id=f"handover-{label}-seed{seed}", scene_seed=seed, execution_seed=seed, case_index=index)
        case["case_hash"] = digest(case)
        result.append(case)
    return result


def _hash_document(document, key):
    if document.get(key) != digest({name: value for name, value in document.items() if name != key}):
        raise ValueError("immutable release scope identity changed")


def _check_unseen(root, seeds, *, own_plan=None):
    for path in Path(root).glob("*/qualification_started.json"):
        usage = read(path)
        if usage["plan_id"] != own_plan and set(seeds) & set(usage["seeds"]):
            raise ValueError("qualification seeds were already queried; register a fresh sealed panel")


def register_scope_plan(archive, plan_id, config, *, qualification_seeds, production_seeds,
                        minimum_qualification_successes=24, reserved_seeds=(), required_quality_flags=()):
    """Freeze the pools and physical pins before qualification outcomes exist."""
    if config.get("backend") != "aspire_robosuite" or config.get("task") != "two_arm_handover":
        raise ValueError("new-seed scope is only supported for pinned ASPIRE handover; EAL remains manifest-strict")
    root = Path(archive).resolve() / "release_scopes"
    plan_id = _identifier(plan_id)
    qualification_seeds, production_seeds = _seeds(qualification_seeds), _seeds(production_seeds)
    development = {case["execution_seed"] for case in config["cases"]}
    if (set(qualification_seeds) & set(production_seeds)
            or (set(qualification_seeds) | set(production_seeds)) & (development | set(reserved_seeds))):
        raise ValueError("development, sealed qualification, production and reserved seed pools must be disjoint")
    if type(minimum_qualification_successes) is not int or not 1 <= minimum_qualification_successes <= len(qualification_seeds):
        raise ValueError("invalid preregistered qualification reliability threshold")
    base = config["cases"][0]
    axes = ("task", "scene_manifest_hash", "asset_family", "condition")
    if any(any(case.get(name) != base.get(name) for name in axes) for case in config["cases"]):
        raise ValueError("one seeded applicability scope requires a single frozen task/configuration/asset condition")
    _check_unseen(root, qualification_seeds, own_plan=plan_id)
    identity = {"schema": "fede.release_scope.plan.v1", "plan_id": plan_id, "registry_root": str(root),
        "backend": config["backend"], "task": config["task"], "pins": _pins(config),
        "case_axes": {name: base[name] for name in axes},
        "development_seeds": sorted(development), "reserved_seeds": list(reserved_seeds),
        "qualification_cases": _new_cases(base, qualification_seeds, "qualification"),
        "production_cases": _new_cases(base, production_seeds, "production"),
        "minimum_qualification_successes": minimum_qualification_successes,
        "required_quality_flags": list(required_quality_flags), "repetitions_per_case": 1,
        "reset_policy": "fresh native reset; no checkpoint or pose assignment", "automatic_retries": 0,
        "information_role": "offline_data_engine", "benchmark_claim": False,
        "holdout_use_policy": "queried qualification seeds become seen for later releases; no repair feedback from this panel",
        "harness_policy": "selected release implementation and complete bundle pinned at binding, before first qualification query"}
    plan = {**identity, "plan_hash": digest(identity)}
    write_once(root / plan_id / "plan.json", plan)
    return plan


def bind_release_scope(archive, plan_id, release, config):
    """Bind a development-qualified release before running its sealed panel."""
    directory = Path(archive).resolve() / "release_scopes" / _identifier(plan_id)
    plan = read(directory / "plan.json")
    _hash_document(plan, "plan_hash")
    if _pins(config) != plan["pins"] or not _case_axes_match(config, plan):
        raise ValueError("release physical/information/runtime/budget pins differ from preregistered scope")
    if (config.get("applicability_scope_plan_hash") != plan["plan_hash"]
            or release.get("applicability_scope_plan_hash") != plan["plan_hash"]):
        raise ValueError("scope must be declared in the program config and release before validation; legacy releases remain strict")
    _hash_document(release, "release_hash")
    if release.get("evidence_mode") != "native" or release["bundle"]["resolved_config_hash"] != digest(config):
        raise ValueError("scope binding requires the exact native qualified release configuration")
    matrix = release.get("matrix", [])
    if (not matrix or any(not row.get("complete") for row in matrix)
            or sum(row.get("success") is True for row in matrix) < release["release_min_successes"]):
        raise ValueError("release development matrix did not pass its frozen reliability threshold")
    _check_unseen(directory.parent, [case["execution_seed"] for case in plan["qualification_cases"]], own_plan=plan_id)
    identity = {"schema": "fede.release_scope.binding.v1", "plan": plan, "plan_id": plan_id,
        "registry_root": str(directory.parent), "plan_hash": plan["plan_hash"],
        "release_hash": release["release_hash"], "program_bundle_hash": release["bundle"]["bundle_hash"],
        "program_bytes_sha256": release["bundle"]["program_bytes_sha256"],
        "program_protocol_hash": release["bundle"]["protocol_hash"],
        "agent_bundle_hash": release["bundle"]["agent_bundle_hash"],
        "contract_hashes": release["bundle"]["contract_hashes"], "resolved_config_hash": digest(config)}
    binding = {**identity, "scope_hash": digest(identity)}
    write_once(directory / "binding.json", binding)
    return binding


def load_scope(scope_path, release, config):
    scope = read(scope_path)
    _hash_document(scope, "scope_hash")
    _hash_document(scope["plan"], "plan_hash")
    _hash_document(release, "release_hash")
    if (scope["resolved_config_hash"] != digest(config) or scope["release_hash"] != release["release_hash"]
            or scope["program_bundle_hash"] != release["bundle"]["bundle_hash"]
            or scope["contract_hashes"] != release["bundle"]["contract_hashes"]
            or scope["plan"]["pins"] != _pins(config)
            or not _case_axes_match(config, scope["plan"])
            or config.get("applicability_scope_plan_hash") != scope["plan_hash"]
            or release.get("applicability_scope_plan_hash") != scope["plan_hash"]):
        raise ValueError("applicability scope does not bind this release/configuration")
    canonical = Path(scope["registry_root"]) / scope["plan_id"] / "binding.json"
    if Path(scope_path).resolve() != canonical.resolve():
        raise ValueError("scope path is outside its immutable registry binding")
    return scope


def _verify_qualification_certificate(scope, certificate):
    """Rebuild authorization from archived native evidence, not an accepted bit."""
    _hash_document(certificate, "qualification_hash")
    cases = {case["case_id"]: case for case in scope["plan"]["qualification_cases"]}
    rows = certificate.get("evidence", [])
    if (certificate.get("schema") != "fede.release_scope.qualification.v1"
            or certificate.get("scope_hash") != scope["scope_hash"]
            or certificate.get("release_hash") != scope["release_hash"] or certificate.get("accepted") is not True
            or certificate.get("planned") != len(cases) or len(rows) != len(cases)
            or {row["case_id"] for row in rows} != set(cases)):
        raise ValueError("sealed independent qualification has not authorized this release")
    roots, successes = set(), 0
    for row in rows:
        path = Path(row["archived_raw_receipt_path"])
        if digest(path.read_bytes()) != row["raw_receipt_sha256"]:
            raise ValueError("independent qualification evidence changed")
        raw, case = read(path), cases[row["case_id"]]
        expected = {"agent_bundle_hash": scope["agent_bundle_hash"], "program_bundle_hash": scope["program_bundle_hash"],
            "case_hash": case["case_hash"], "protocol_hash": scope["program_protocol_hash"],
            "budget_hash": scope["contract_hashes"]["budget"], "execution_role": "program_validation",
            "task": scope["plan"]["task"], "seed": case["execution_seed"], "program_hash": scope["program_bytes_sha256"]}
        if any(raw.get(key) != value for key, value in expected.items()):
            raise ValueError("independent qualification native identity changed")
        root = raw.get("physical_episode_id")
        fields = native_fields(raw)
        if (not isinstance(root, str) or not root or root in roots or raw.get("resume_from") or row.get("physical_episode_id") != root
                or fields["native_terminal_confirmed"] is not True or type(fields["native_action_count"]) is not int
                or fields["native_action_count"] <= 0
                or fields["infrastructure_failure"] or fields.get("truncated") or type(fields["task_success"]) is not bool
                or row.get("valid_terminal") is not True or row.get("task_success") != fields["task_success"]):
            raise ValueError("independent qualification requires valid distinct terminal physical roots")
        roots.add(root)
        successes += fields["task_success"]
        if scope["plan"]["required_quality_flags"]:
            quality_ref = row.get("quality_report") or {}
            quality_path = Path(quality_ref.get("path", ""))
            if not quality_path.is_file() or digest(quality_path.read_bytes()) != quality_ref.get("sha256"):
                raise ValueError("independent qualification quality evidence changed")
            quality = read(quality_path)
            if (quality.get("raw_receipt_sha256") != row["raw_receipt_sha256"] or any(
                    quality.get("checks", {}).get(flag) is not True for flag in scope["plan"]["required_quality_flags"])):
                raise ValueError("independent qualification quality gate did not pass")
    if (certificate.get("physical_roots") != len(roots) or certificate.get("successes") != successes
            or certificate.get("invalid_or_unresolved_cases") != []
            or successes < scope["plan"]["minimum_qualification_successes"]):
        raise ValueError("independent qualification denominator or reliability threshold changed")


def authorize_release_case(scope_path, release, config, case, *, execution_role, qualification_path=None):
    scope = load_scope(scope_path, release, config)
    plan = scope["plan"]
    directory = Path(scope["registry_root"]) / scope["plan_id"]
    if execution_role == "program_validation":
        if case not in plan["qualification_cases"]:
            raise ValueError("case is outside the preregistered sealed qualification pool")
        _check_unseen(directory.parent, [row["execution_seed"] for row in plan["qualification_cases"]], own_plan=scope["plan_id"])
        write_once(directory / "qualification_started.json", {"schema": "fede.release_scope.query.v1",
            "plan_id": scope["plan_id"], "scope_hash": scope["scope_hash"],
            "seeds": [row["execution_seed"] for row in plan["qualification_cases"]],
            "role": "sealed_validation_only_not_repair_feedback"})
    elif execution_role == "production_collection":
        if case not in plan["production_cases"]:
            raise ValueError("case is outside the preregistered production pool")
        certificate_path = Path(qualification_path or directory / "qualification.json")
        if not certificate_path.is_file():
            raise ValueError("sealed independent qualification has not authorized this release")
        certificate = read(certificate_path)
        _verify_qualification_certificate(scope, certificate)
    else:
        raise ValueError("new-seed scope authorizes only sealed program validation or production collection")
    return scope


def qualify_release_scope(scope_path, release, config, receipts):
    scope = load_scope(scope_path, release, config)
    cases = {case["case_id"]: case for case in scope["plan"]["qualification_cases"]}
    if len(receipts) != len(cases) or {row["case_id"] for row in receipts} != set(cases):
        raise ValueError("qualification requires every preregistered case exactly once")
    directory = Path(scope["registry_root"]) / scope["plan_id"]
    evidence, roots, successes, failures = [], set(), 0, []
    for receipt in sorted(receipts, key=lambda row: row["case_id"]):
        case = cases[receipt["case_id"]]
        authorize_release_case(scope_path, release, config, case, execution_role="program_validation")
        path = Path(receipt["raw_receipt_path"])
        data = path.read_bytes()
        if digest(data) != receipt["raw_receipt_sha256"]:
            raise ValueError("qualification raw receipt hash mismatch")
        raw = read(path)
        expected = {"agent_bundle_hash": scope["agent_bundle_hash"], "program_bundle_hash": scope["program_bundle_hash"],
            "case_hash": case["case_hash"], "protocol_hash": scope["program_protocol_hash"],
            "budget_hash": scope["contract_hashes"]["budget"], "execution_role": "program_validation",
            "task": config["task"], "seed": case["execution_seed"], "program_hash": scope["program_bytes_sha256"]}
        if any(raw.get(key) != value for key, value in expected.items()):
            raise ValueError("qualification native identity differs from the scoped release/case")
        root = raw.get("physical_episode_id")
        if not isinstance(root, str) or not root or root in roots or raw.get("resume_from"):
            raise ValueError("qualification requires distinct fresh native roots without checkpoint reuse")
        roots.add(root)
        fields = native_fields(raw)
        valid = (fields["native_terminal_confirmed"] is True and type(fields["native_action_count"]) is int
                 and fields["native_action_count"] > 0
                 and not fields["infrastructure_failure"] and not fields.get("truncated")
                 and type(fields["task_success"]) is bool)
        quality_evidence = None
        if scope["plan"]["required_quality_flags"]:
            quality_ref = receipt.get("quality_report", {})
            quality_path = Path(quality_ref.get("path", ""))
            if not quality_path.is_file() or digest(quality_path.read_bytes()) != quality_ref.get("sha256"):
                raise ValueError("qualification requires a verifiable independent quality report")
            quality = read(quality_path)
            valid &= quality.get("raw_receipt_sha256") == receipt["raw_receipt_sha256"] and all(
                quality.get("checks", {}).get(flag) is True for flag in scope["plan"]["required_quality_flags"])
            quality_target = directory / "qualification_evidence" / (quality_ref["sha256"][7:] + ".quality.json")
            write_bytes_once(quality_target, quality_path.read_bytes())
            quality_evidence = {"path": str(quality_target), "sha256": quality_ref["sha256"]}
        successes += int(valid and fields["task_success"] is True)
        if not valid:
            failures.append(case["case_id"])
        target = directory / "qualification_evidence" / (receipt["raw_receipt_sha256"][7:] + ".json")
        write_bytes_once(target, data)
        evidence.append({"case_id": case["case_id"], "physical_episode_id": root,
            "raw_receipt_sha256": receipt["raw_receipt_sha256"], "archived_raw_receipt_path": str(target),
            "valid_terminal": valid, "task_success": fields["task_success"], "quality_report": quality_evidence})
    accepted = not failures and successes >= scope["plan"]["minimum_qualification_successes"]
    identity = {"schema": "fede.release_scope.qualification.v1", "scope_hash": scope["scope_hash"],
        "release_hash": release["release_hash"], "planned": len(cases), "physical_roots": len(roots),
        "successes": successes, "invalid_or_unresolved_cases": failures, "accepted": accepted,
        "minimum_successes": scope["plan"]["minimum_qualification_successes"], "evidence": evidence,
        "scope_statement": "one sealed descriptive qualification panel; no 99% reliability claim"}
    certificate = {**identity, "qualification_hash": digest(identity)}
    write_once(directory / "qualification.json", certificate)
    return certificate


def validate_collection_case(release, config, case, *, execution_role, scope_path=None, qualification_path=None):
    if case in config["cases"]:
        return None
    if config["backend"] != "aspire_robosuite" or scope_path is None:
        raise ValueError("collection case is outside the frozen release manifest scope")
    return authorize_release_case(scope_path, release, config, case, execution_role=execution_role,
                                  qualification_path=qualification_path)
