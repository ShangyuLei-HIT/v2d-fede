"""Bounded scene requests, immutable instances and independent qualifications.

The sampler is called only for new procedural requests. Loading, qualification
and replay operate on an already materialized manifest. A native qualifier is
an execution service, never a JSON file supplied by a policy.
"""
from __future__ import annotations

import importlib
import json
import os
import secrets
import sys
import time
from pathlib import Path

DEFAULT_BUDGET = {"static_candidates": 32, "native_initializations": 8,
                  "native_witnesses": 3, "wall_seconds": 7200.0}
ROBOTS = {"tote_exchange": "pal_tiago_dual", "logistics_sorting": "g1_dex3"}


def write_new_json(path, value):
    """Publish one receipt without replacing any earlier evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    partial = path.with_name(path.name + ".partial")
    with partial.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    # Hard-link publication is atomic and fails if another writer won.
    os.link(partial, path)
    partial.unlink()


def load_scene(path):
    from .contracts import validate_scene_manifest, verify_manifest_files

    path = Path(path).resolve()
    if path.is_dir():
        path /= "scene_manifest.json"
    manifest = json.loads(path.read_text())
    validate_scene_manifest(manifest)
    verify_manifest_files(manifest, path.parent)
    return manifest


def sample_scene(*, task, robot=None, seed, profile="randomized", split="dev",
                 candidate_index=0, repetition=0, source_root=None):
    if task not in ROBOTS or (robot or ROBOTS[task]) not in {"g1_dex3", "pal_tiago_dual"}:
        raise ValueError("unsupported task/embodiment combination")
    module = importlib.import_module(".tote" if task == "tote_exchange" else ".sorting", __package__)
    spec = module.sample_scene(seed=seed, robot=ROBOTS[task], profile=profile,
        split=split, candidate_index=candidate_index, repetition=repetition, source_root=source_root)
    from .embodiments import deploy_scene_spec
    return deploy_scene_spec(spec, robot or ROBOTS[task])


def _budget(value):
    budget = {**DEFAULT_BUDGET, **(value or {})}
    if set(budget) != set(DEFAULT_BUDGET):
        raise ValueError("unknown generation budget field")
    for name in ("static_candidates", "native_initializations", "native_witnesses"):
        if type(budget[name]) is not int or budget[name] < 1:
            raise ValueError("generation counts must be positive integers")
    if not 0 < float(budget["wall_seconds"]) < float("inf"):
        raise ValueError("wall_seconds must be positive and finite")
    return budget


class SceneDeadlineExceeded(TimeoutError):
    """A supervised scene operation exhausted its frozen wall budget."""


def _cpu_worker():
    """Narrow subprocess entry: CPU compilation/validation/cache I/O only."""
    import shutil
    request = json.loads(Path(sys.argv[-1]).read_text())
    output = Path(request["worker_output"])
    operation, arguments = request["operation"], request["arguments"]
    try:
        if operation == "load":
            value = load_scene(arguments["path"])
        elif operation == "compile":
            from .compiler import compile_scene
            value = compile_scene(arguments["spec"], Path(arguments["output"]))
        elif operation == "validate":
            from .validation import validate_scene
            value = validate_scene(arguments["path"])
            if "fidelity" not in value and value.get("scope") != "static_original_bytes":
                try:
                    from .fidelity import audit_scene
                except ImportError:
                    value["fidelity"] = {"status": "unknown", "reason": "fidelity audit service unavailable"}
                else:
                    value["fidelity"] = audit_scene(arguments["path"])
        elif operation == "cache":
            value = load_qualification(arguments["cache_receipt"], arguments["manifest"], versions=arguments["versions"])
            origin, target = Path(arguments["cache_receipt"]).resolve().parent, Path(arguments["target"])
            for relative, digest in value["evidence"].items():
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Preserve the qualified receipt's relative references in a new
                # self-contained evidence copy, without linking to old paths.
                with (origin / relative).open("rb") as source, destination.open("xb") as stream:
                    shutil.copyfileobj(source, stream)
                from .contracts import file_sha256
                if file_sha256(destination) != digest:
                    raise ValueError("qualification cache evidence changed during copy")
        else:
            raise ValueError("unknown supervised CPU operation")
        result = {"status": "passed", "value": value}
    except Exception as exc:  # noqa: BLE001 - subprocess receipt boundary preserves failures
        result = {"status": "failed", "error_type": type(exc).__name__, "reason": str(exc),
                  "failure_class": "constraint_rejected" if isinstance(exc, ValueError) and operation == "compile" else "dependency_error"}
    write_new_json(output / "result.json", result)


def isolated_cpu_call(operation, arguments, output, *, deadline):
    """Give native USD code a killable process and one absolute monotonic deadline."""
    from .native import supervise_process

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    request = {"operation": operation, "arguments": arguments, "worker_output": str(output.resolve())}
    write_new_json(output / "request.json", request)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        write_new_json(output / "lifecycle.json", {"launched": False, "timed_out": True})
        raise SceneDeadlineExceeded("scene wall budget exhausted before " + operation)
    command = [sys.executable, "-c", "from fede.eal.scenes.generator import _cpu_worker; _cpu_worker()", str(output / "request.json")]
    started = time.monotonic()
    code, timed_out = supervise_process(command, output=output, deadline=deadline, log_name="worker.log")
    write_new_json(output / "lifecycle.json", {"launched": True, "exit_code": code,
        "timed_out": timed_out, "wall_seconds": time.monotonic() - started})
    if timed_out or time.monotonic() > deadline:
        raise SceneDeadlineExceeded("scene wall budget exhausted during " + operation)
    if code != 0 or not (output / "result.json").is_file():
        raise RuntimeError("supervised CPU " + operation + " failed without a result")
    result = json.loads((output / "result.json").read_text())
    if result["status"] != "passed":
        if result["failure_class"] == "constraint_rejected":
            raise ValueError(result["reason"])
        raise RuntimeError(result["reason"])
    return result["value"]


def qualify_scene(path, output, *, qualification="certified", native_qualifier=None,
                  versions=None, timeout_s=7200.0, cache_receipt=None):
    """Write independent evidence; static/asset I/O has a supervised deadline."""
    from .contracts import file_sha256, make_qualification, validate_qualification

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + timeout_s
    manifest = isolated_cpu_call("load", {"path": str(Path(path).resolve())}, output / "load_worker", deadline=deadline)
    if cache_receipt is not None:
        if qualification != "certified":
            raise ValueError("qualification cache is available only in certified mode")
        cached = isolated_cpu_call("cache", {"cache_receipt": str(Path(cache_receipt).resolve()),
            "manifest": manifest, "versions": versions, "target": str(output)}, output / "cache_worker", deadline=deadline)
        write_new_json(output / "cache_reuse.json", {"source": str(Path(cache_receipt).resolve()),
            "source_sha256": file_sha256(cache_receipt), "scene_content_hash": manifest["scene_content_hash"],
            "policy_executed": False, "evidence_storage": "copied_and_hash_verified"})
        write_new_json(output / "qualification.json", cached)
        return cached
    static = isolated_cpu_call("validate", {"path": str(Path(path).resolve())}, output / "static_worker", deadline=deadline)
    write_new_json(output / "static_validation.json", static)
    receipt = make_qualification(manifest, qualification=qualification)
    receipt.setdefault("metadata", {})["native_execution_counts"] = {
        "reserved_initializations": 0, "actual_initializations": 0, "witnesses_started": 0}
    receipt["metadata"]["fidelity"] = static.get("fidelity", {"status": "unknown"})
    is_static = manifest.get("metadata", {}).get("scene_mode") == "static"
    if is_static:
        receipt["metadata"]["fidelity"] = {"status": "not_applicable",
            "scope": "authored_static_regression", "scene_content_hash": manifest["scene_content_hash"],
            "reason": "Original scene bytes are preserved; no new industrial appearance claim."}
    receipt["metadata"]["fidelity_evidence_ref"] = "static_validation.json"
    receipt["evidence"]["static_validation.json"] = file_sha256(output / "static_validation.json")
    for level, value in static.get("levels", {}).items():
        if level in receipt["levels"]:
            receipt["levels"][level] = value
    fidelity = receipt["metadata"]["fidelity"]
    if not static["valid"]:
        receipt.update(status="failed", failure_class="constraint_rejected")
    elif qualification == "diagnostic":
        receipt.update(status="passed", failure_class=None)
    elif not is_static and (fidelity.get("status") != "passed" or fidelity.get("scene_content_hash") != manifest["scene_content_hash"]):
        receipt.update(status="failed", failure_class="feasibility_unknown")
        receipt["levels"]["V2"]["checks"].append("industrial fidelity audit has not passed for this scene")
    elif native_qualifier is None:
        receipt.update(status="failed", failure_class="dependency_error")
        receipt["levels"]["V2"]["checks"].append("native qualification service is unavailable")
    else:
        # Expected versions constrain worker selection; only verified worker
        # evidence may populate the final certified version map.
        receipt["versions"] = dict(versions or {})
        receipt = native_qualifier(Path(path), output / "native", receipt,
            timeout_s=max(0.0, deadline - time.monotonic()))
    if time.monotonic() > deadline:
        receipt.update(status="failed", failure_class="budget_exhausted")
    receipt["timings"]["qualification_wall_s"] = time.monotonic() - started
    validate_qualification(receipt)
    write_new_json(output / "qualification.json", receipt)
    return receipt


def load_qualification(path, manifest, *, versions):
    """Reuse requires worker identity, runtime settings, fidelity and every evidence byte."""
    from .contracts import canonical_hash, file_sha256, validate_qualification
    from .native import verify_worker_identity

    if not versions:
        raise ValueError("qualification reuse requires the complete current version identity")
    path = Path(path).resolve()
    receipt = validate_qualification(json.loads(path.read_text()))
    if receipt["qualification"] != "certified" or receipt["status"] != "passed":
        raise ValueError("qualification cache entry is not certified")
    if receipt["versions"] != versions:
        raise ValueError("qualification cache versions differ")
    for name in ("scene_content_hash", "scene_spec_hash", "initialization_spec_hash"):
        if receipt[name] != manifest[name]:
            raise ValueError("qualification cache scene or initialization differs")
    metadata = receipt.get("metadata", {})
    fidelity, settings_hash = metadata.get("fidelity", {}), metadata.get("runtime_settings_hash")
    health = metadata.get("render_health", {})
    fidelity_status = "not_applicable" if manifest.get("metadata", {}).get("scene_mode") == "static" else "passed"
    if (fidelity.get("status") != fidelity_status or fidelity.get("scene_content_hash") != manifest["scene_content_hash"]
            or health.get("scope") != "render_health" or health.get("status") != "passed"
            or health.get("scene_content_hash") != manifest["scene_content_hash"] or not settings_hash):
        raise ValueError("qualification lacks fidelity structure, independent render health or worker settings evidence")
    if health.get("evidence_ref") not in receipt["evidence"]:
        raise ValueError("independent render health evidence lacks qualification hash binding")
    for relative, digest in receipt["evidence"].items():
        evidence, current = path.parent / relative, path.parent
        for part in Path(relative).parts:
            current /= part
            if current.is_symlink():
                raise ValueError("qualification cache contains a symlink: " + relative)
        if not evidence.is_file() or file_sha256(evidence) != digest:
            raise ValueError("qualification cache evidence missing or changed: " + relative)
    for worker in ("witness", "cold_initialization"):
        root = path.parent / "native" / worker
        verify_worker_identity(root, versions)
        settings = json.loads((root / "worker_runtime_settings.json").read_text())
        if settings.get("sha256") != settings_hash or canonical_hash(
                {key: value for key, value in settings.items() if key != "sha256"}) != settings_hash:
            raise ValueError("qualification witness/cold runtime settings differ")
    def proof(relative):
        from .contracts import logical_path
        relative = logical_path(relative)
        if relative not in receipt["evidence"]:
            raise ValueError("qualification supporting proof lacks hash binding: " + relative)
        value = json.loads((path.parent / relative).read_text())
        if not isinstance(value, dict):
            raise TypeError("qualification supporting proof is not an object: " + relative)
        return value

    static = proof(metadata.get("fidelity_evidence_ref", ""))
    if not static.get("valid") or static.get("levels", {}).get("V0", {}).get("status") != "passed":
        raise ValueError("qualification contradicts failed static validation")
    if receipt["levels"]["V0"] != static["levels"]["V0"]:
        raise ValueError("qualification V0 differs from its static validation proof")
    if fidelity_status == "not_applicable":
        if (static.get("scope") != "static_original_bytes" or fidelity.get("scope") != "authored_static_regression"):
            raise ValueError("fidelity exemption requires a verified authored static scene")
    elif static.get("fidelity") != fidelity:
        raise ValueError("qualification fidelity differs from its measured static audit")
    render = proof(health["evidence_ref"])
    if any(render.get(key) != health.get(key) for key in ("status", "scope", "scene_content_hash")):
        raise ValueError("qualification render health contradicts the actual renderer report")
    render_request = proof("native/render_review/request.json")
    if any(render.get(key) != value for key, value in render_request.items()):
        raise ValueError("render health report differs from its frozen renderer request")
    expected_views = render_request.get("views", [])
    frames = render.get("frames", [])
    if (not expected_views or len(frames) != len(expected_views)
            or sorted(row.get("name", "") for row in frames) != sorted(row.get("name", "") for row in expected_views)):
        raise ValueError("render health report did not capture every requested view")
    renderer_lifecycle = proof("native/render_supervisor/lifecycle.json")
    if renderer_lifecycle.get("exit_code") != 0 or renderer_lifecycle.get("timed_out") is not False:
        raise ValueError("qualification renderer did not complete successfully")
    if not isinstance(render.get("frames"), list) or not render["frames"]:
        raise ValueError("qualification renderer has no actual frame evidence")
    for frame in render["frames"]:
        from .contracts import logical_path
        relative = (Path(health["evidence_ref"]).parent / logical_path(frame["path"])).as_posix()
        if receipt["evidence"].get(relative) != frame.get("sha256") or frame.get("measurements", {}).get("passed") is not True:
            raise ValueError("qualification render frame is unbound or failed health checks")
    workers = {}
    for kind in ("witness", "cold_initialization"):
        base = "native/" + kind + "/"
        actual = proof(base + "native_receipt.json")
        request = proof(base + "native_request.json")
        result = proof(base + "result.json")
        lifecycle = proof(base + "lifecycle.json")
        identity = proof(base + "worker_identity.json")
        for name in ("worker_identity_verification.json", "source_verification.json", "worker_runtime_settings.json"):
            proof(base + name)
        archive = proof(base + "runtime_dependencies/index.json")
        for item in archive["files"].values():
            if receipt["evidence"].get(base + "runtime_dependencies/" + item["archive_path"]) != item["sha256"]:
                raise ValueError("worker runtime archive file lacks qualification hash binding")
        scene_identity = identity.get("groups", {}).get("scene_runtime", {}).get("metadata", {})
        if any(scene_identity.get(key) != manifest[key] for key in ("scene_content_hash", "initialization_spec_hash")):
            raise ValueError("worker identity does not bind this scene and initialization")
        expected_mode = "qualification" if kind == "witness" else "initialization"
        if (request.get("task") != manifest["task"]["id"] or request.get("expected_versions") != versions
                or request.get("mode") != expected_mode or (kind == "witness" and request.get("reference") is not True)):
            raise ValueError("qualification worker request does not match its claimed execution")
        if kind == "cold_initialization" and request.get("expected_runtime_settings") != settings_hash:
            raise ValueError("cold initialization did not request the witness runtime settings")
        if (actual.get("status") != "valid" or actual.get("versions") != versions or actual.get("failure_class") is not None
                or lifecycle.get("exit_code") != 0 or lifecycle.get("timed_out") is not False
                or result.get("lifecycle") != lifecycle or result.get("worker_versions") != versions
                or result.get("worker_runtime_settings_hash") != settings_hash
                or any(result.get(key) != value for key, value in actual.items())):
            raise ValueError("qualification contradicts actual failed or inconsistent worker evidence")
        if proof(base + "native_physics_properties.json").get("status") != "passed":
            raise ValueError("qualification lacks passed native cooked physics measurements")
        if kind == "witness":
            rendering_inputs = identity.get("groups", {}).get("rendering", {}).get("files", {})
            if (render.get("tool_sha256") != rendering_inputs.get("workspace/tools/render_eal_scene_review.py")
                    or render.get("helper_sha256") != rendering_inputs.get("skills/isaac-sim-rendering/scripts/look_at_camera.py")):
                raise ValueError("render health tool or camera helper differs from worker runtime identity")
            if actual.get("task_success") is not True or actual.get("witness") != receipt["witness"]:
                raise ValueError("qualification contradicts actual full-task witness outcome")
            if actual.get("privileged_inputs_used", []) != receipt["privileged_inputs_used"]:
                raise ValueError("qualification privilege declaration differs from native execution")
            for level in ("V2", "V3"):
                actual_level = actual.get("levels", {}).get(level, {})
                expected_level = {**actual_level, "evidence_refs": [base + "native_receipt.json"]}
                if actual_level.get("status") != "passed" or receipt["levels"][level] != expected_level:
                    raise ValueError("qualification native level differs from actual worker evidence")
            if actual.get("native_initializations") == 2 and proof(base + "witness_native_physics_properties.json").get("status") != "passed":
                raise ValueError("witness cold reset lacks passed native physics measurements")
        workers[kind] = actual
    witness, cold = workers["witness"], workers["cold_initialization"]
    if canonical_hash(witness.get("initial_state")) != receipt["initial_state_digest"]:
        raise ValueError("qualification initial state digest differs from measured witness")
    counts = metadata.get("native_execution_counts", {})
    first_count, cold_count = witness.get("native_initializations"), cold.get("native_initializations")
    if (type(first_count) is not int or not 1 <= first_count <= 2 or cold_count != 1
            or counts.get("actual_initializations") != first_count + cold_count
            or counts.get("reserved_initializations") != 3 or counts.get("witnesses_started") != 1):
        raise ValueError("qualification initialization counts contradict actual workers")
    comparison = proof(receipt["cold_start"]["evidence_ref"])
    if any(comparison.get(key) != receipt["cold_start"].get(key) for key in ("status", "comparison_tier", "process_mode")):
        raise ValueError("qualification cold-start summary contradicts its comparison proof")
    if manifest["task"]["id"] == "tote_exchange":
        from ..tote_replay import _compare
        drift, errors = {}, []
        _compare(witness.get("initial_state"), cold.get("initial_state"), "world_fact", drift, errors)
    else:
        from ..sorting_replay import compare_sorting_initial_state
        measured = compare_sorting_initial_state(witness.get("initial_state"), cold.get("initial_state"))
        drift, errors = measured["max_errors"], measured["differences"]
    if errors or comparison.get("errors") != errors or comparison.get("max_abs") != drift:
        raise ValueError("qualification cold state comparison cannot be reproduced from measured states")
    return receipt


def build_request(*, output, task, robot=None, seed=None, profile="randomized", split="dev",
                  qualification="certified", repetition=0, budget=None, source_root=None,
                  native_qualifier=None, versions=None):
    from .contracts import canonical_hash, make_generation_attempt, validate_generation_attempt

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("scene request output already exists: " + str(output))
    if task not in ROBOTS or (robot or ROBOTS[task]) not in {"g1_dex3", "pal_tiago_dual"}:
        raise ValueError("unsupported task/embodiment combination")
    if qualification not in {"certified", "diagnostic"}:
        raise ValueError("unknown qualification mode")
    if seed is None:
        seed = secrets.randbits(64)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("episode seed must be uint64")
    limits = _budget(budget)
    request = {"schema": "fede.eal.scene_request.v1", "task": task, "robot": robot or ROBOTS[task],
        "episode_seed": seed, "profile": profile, "split": split, "repetition": repetition,
        "qualification": qualification, "seed_policy_version": "seed_policy_v2", "budget": limits}
    request["request_id"] = canonical_hash(request).removeprefix("sha256:")
    output.mkdir(parents=True)
    write_new_json(output / "request.json", request)
    start, native_count = time.monotonic(), 0
    native_charged, native_actual, native_known, witness_count = 0, 0, True, 0
    attempts, accepted = [], None
    failure = "budget_exhausted"
    for index in range(limits["static_candidates"]):
        if time.monotonic() - start >= limits["wall_seconds"]:
            break
        candidate_start = time.monotonic()
        directory = output / "generation" / request["request_id"] / f"candidate_{index:03d}"
        directory.mkdir(parents=True)
        attempt = make_generation_attempt(request["request_id"], seed, index,
                                           qualification=qualification)
        candidate_reserved, candidate_counts_received = False, False
        try:
            spec = sample_scene(task=task, robot=request["robot"], seed=seed, profile=profile,
                split=split, candidate_index=index, repetition=repetition, source_root=source_root)
            write_new_json(directory / "sampled_spec.json", spec)
            attempt["stage"] = "compile"
            manifest = isolated_cpu_call("compile", {"spec": spec, "output": str(directory / "scene")},
                directory / "compile_worker", deadline=start + limits["wall_seconds"])
            attempt.update(scene_spec_hash=manifest["scene_spec_hash"],
                           scene_content_hash=manifest["scene_content_hash"])
            scene_path = directory / "scene" / "scene_manifest.json"
            qualifier = native_qualifier
            if qualification == "certified":
                if native_charged + 3 > limits["native_initializations"] or witness_count >= limits["native_witnesses"]:
                    attempt.update(status="rejected", failure_class="budget_exhausted",
                                   reason="native candidate budget exhausted", stage="V2")
                    failure = "budget_exhausted"
                    validate_generation_attempt(attempt)
                    write_new_json(directory / "attempt.json", attempt)
                    attempts.append(attempt)
                    break
                if qualifier is not None:
                    native_count += 1
                    native_charged += 3
                    candidate_reserved = True
            qpath = output / "qualification" / f"candidate_{index:03d}"
            receipt = qualify_scene(scene_path, qpath, qualification=qualification,
                native_qualifier=qualifier, versions=versions,
                timeout_s=limits["wall_seconds"] - (time.monotonic() - start))
            counts = receipt.get("metadata", {}).get("native_execution_counts", {})
            actual = counts.get("actual_initializations")
            if qualification == "certified" and qualifier is not None:
                if type(actual) is int and 0 <= actual <= 3:
                    candidate_counts_received = True
                    native_actual += actual
                    native_charged -= 3 - actual
                else:
                    native_known = False
                witness_count += counts.get("witnesses_started", 0)
            if time.monotonic() - start > limits["wall_seconds"]:
                receipt = {**receipt, "status": "failed", "failure_class": "budget_exhausted"}
            attempt.update(level_results=receipt["levels"],
                stage="V3" if qualification == "certified" else "V1",
                refs={"scene_manifest": str(scene_path.relative_to(output)),
                      "qualification": str((qpath / "qualification.json").relative_to(output))})
            if receipt["status"] == "passed":
                attempt.update(status="accepted", failure_class=None, reason="requested qualification passed")
                accepted = attempt["refs"]
            else:
                failure = receipt["failure_class"] or "feasibility_unknown"
                attempt.update(status="error" if failure == "dependency_error" else "rejected",
                               failure_class=failure, reason="requested qualification did not pass")
        except (SceneDeadlineExceeded, TimeoutError) as exc:
            failure = "budget_exhausted"
            attempt.update(status="rejected", failure_class=failure, reason=str(exc))
        except (OSError, ImportError, RuntimeError) as exc:
            failure = "dependency_error"
            attempt.update(status="error", failure_class=failure,
                           reason=f"{type(exc).__name__}: {exc}")
        except ValueError as exc:
            failure = "constraint_rejected"
            attempt.update(status="rejected", failure_class=failure, reason=str(exc))
        if candidate_reserved and not candidate_counts_received:
            native_known = False
        attempt["elapsed_s"] = time.monotonic() - candidate_start
        validate_generation_attempt(attempt)
        write_new_json(directory / "attempt.json", attempt)
        attempts.append(attempt)
        if accepted or failure in {"dependency_error", "budget_exhausted"}:
            break
    result = {"schema": "fede.eal.scene_request_result.v1", "request_id": request["request_id"],
        "episode_seed": seed, "qualification": qualification,
        "status": "accepted" if accepted else "failed", "accepted": accepted,
        "failure_class": None if accepted else failure, "candidate_count": len(attempts),
        "native_candidates": native_count, "native_initializations_charged": native_charged,
        "native_initializations_actual": native_actual if native_known else None,
        "native_witnesses_started": witness_count, "wall_seconds": time.monotonic() - start,
        "policy_executed": False, "valid_for_policy_metrics": False}
    write_new_json(output / "result.json", result)
    return result
