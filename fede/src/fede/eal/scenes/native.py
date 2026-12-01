"""Isolated native execution services for scene qualification and replay."""
from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .generator import load_scene, write_new_json
from ..timing import get_timing_recorder, timing_span

ROOT = Path(__file__).resolve().parents[4]


def execution_identity(task, scene_manifest=None):
    """Return hash identities and resolvable selected runtime input bytes.

    This deliberately fails on missing selected inputs. It does not claim to
    capture an entire OS/driver installation or provide an offline resolver.
    """
    from .contracts import canonical_hash, file_sha256

    if task not in {"tote_exchange", "logistics_sorting"}:
        raise ValueError("unsupported native task")
    sdk = Path(os.environ.get("ISAAC_PATH", "/isaac-sim")).resolve()
    scene_manifest = scene_manifest or os.environ.get("FEDE_EAL_SCENE_MANIFEST")
    selected_robot = load_scene(scene_manifest)["embodiment"]["id"] if scene_manifest else None
    groups, locators = {}, {}

    def add_group(name, paths, metadata=None):
        paths = sorted({Path(path).absolute() for path in paths})
        if not paths:
            raise FileNotFoundError("empty required runtime dependency group: " + name)
        files = {}
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.is_relative_to(ROOT.resolve()):
                logical = "workspace/" + path.relative_to(ROOT.resolve()).as_posix()
            elif path.is_relative_to(sdk):
                logical = "sdk/" + path.relative_to(sdk).as_posix()
            elif path.is_relative_to(Path("/root/.codex/skills")):
                logical = "skills/" + path.relative_to(Path("/root/.codex/skills")).as_posix()
            else:
                raise ValueError("selected dependency outside registered workspace/SDK/skill roots")
            files[logical] = file_sha256(path)
            locators[logical] = str(path.resolve())
        groups[name] = {"files": files, "metadata": metadata or {}}

    common = ROOT / "src/fede/eal"
    add_group("eal_source_closure", common.rglob("*.py"))
    add_group("cap_executor", [common / "offline_cap.py", common / "cap_bridge.py",
        ROOT / "src/fede_runtime/permissions.py", *sorted((ROOT / "src/fede/providers").rglob("*.py"))])
    add_group("validator", [common / "scenes/native.py", common / "scenes/generator.py",
                            ROOT / "tools/run_eal_scene_native.py"])
    add_group("rendering", [ROOT / "tools/render_eal_scene_review.py",
        Path("/root/.codex/skills/isaac-sim-rendering/scripts/look_at_camera.py")])
    add_group("action_contract", [common / "schema.py", common / "adapters/base.py"])
    add_group("observation_contract", [common / "schema.py"])
    if task == "tote_exchange":
        robot = ROOT / "assets/robots/pal_tiago_dual"
        profile = json.loads((robot / "profile.json").read_text())
        add_group("robot", [ROOT / "configs/robots/catalog.json", robot / "profile.json",
                             ROOT / profile["usd_path"], *sorted((robot / "source").glob("*.xml"))])
        add_group("controller", [common / "tiago_exchange_program.py", common / "tiago_procedural_reference.py",
                                 common / "tiago_exchange_policy.py", common / "tiago_kinematics.py"])
        add_group("grader", [common / "tasks/tote_exchange.py", common / "tasks/tote_terminal.py"])
        add_group("task", [common / "tasks/tote_exchange.py"])
        add_group("sensors", [common / "tiago_camera.py", common / "tote_rgbd.py"])
        if scene_manifest and selected_robot == "g1_dex3":
            base = ROOT / "assets/real2sim/logistics_sorting_benchmark"
            add_group("robot", [ROOT / "configs/robots/catalog.json", base / "assets/robot/calibration.json",
                                 base / "assets/robot/g1_29dof_with_hand.urdf",
                                 base / "assets/robot/g1_grasp/g1_closd_grasp_deploy.xml",
                                 base / "logistics_sorting_isaac/scene.usda"])
            add_group("controller", [common / "g1_kinematics.py",
                common / "g1_tote_grasp_probe.py", common / "g1_exchange_policy.py",
                common / "g1_navigation.py", common / "g1_scan_plan.py",
                common / "source_collision_geometry.py", common / "tote_work_order.py",
                *sorted((base / "src/logistics_benchmark").rglob("*.py")),
                *sorted((base / "vendor/holosoma_inference/g1_control").rglob("*.py")),
                *[base / "assets/models" / name for name in ("amo_jit.pt", "adapter_jit.pt", "adapter_norm_stats.pt", "manifest.json")]])
            from .catalog import sorting_runtime_contract
            runtime = sorting_runtime_contract()
            add_group("settings", [ROOT / name for name in runtime["runtime_settings"]["inputs"]],
                      {"effective": runtime["runtime_settings"]["effective"]})
    else:
        base = ROOT / "assets/real2sim/logistics_sorting_benchmark"
        package = base / "src/logistics_benchmark"
        if selected_robot == "pal_tiago_dual":
            robot = ROOT / "assets/robots/pal_tiago_dual"
            profile = json.loads((robot / "profile.json").read_text())
            add_group("robot", [ROOT / "configs/robots/catalog.json", robot / "profile.json",
                ROOT / profile["usd_path"], *sorted((robot / "source").glob("*.xml"))])
        else:
            add_group("robot", [ROOT / "configs/robots/catalog.json", base / "assets/robot/calibration.json",
                                 base / "assets/robot/g1_29dof_with_hand.urdf",
                                 base / "assets/robot/g1_grasp/g1_closd_grasp_deploy.xml"])
        vendor_files = sorted((base / "vendor/holosoma_inference/g1_control").rglob("*.py"))
        if not vendor_files and selected_robot != "pal_tiago_dual":
            raise FileNotFoundError("installed G1 controller package is missing")
        add_group("controller", [*package.rglob("*.py"),
            *(vendor_files if selected_robot != "pal_tiago_dual" else []),
            *([base / "assets/models" / name for name in ("amo_jit.pt", "adapter_jit.pt", "adapter_norm_stats.pt", "manifest.json")]
              if selected_robot != "pal_tiago_dual" else []),
            ROOT / "tools/run_eal_sorting_native.py"])
        add_group("grader", [package / "evaluator.py", package / "runtime/backends/isaac_logistics.py"])
        add_group("task", [base / "tasks/physical_sorting_v2.json", base / "tasks/judgement/realistic_v1.json"])
        add_group("sensors", [package / "runtime/backends/isaac.py"])
        from .catalog import sorting_runtime_contract
        scene_directory = Path(scene_manifest).resolve() if scene_manifest else None
        if scene_directory is not None and scene_directory.is_file():
            scene_directory = scene_directory.parent
        if scene_directory is not None:
            scene_document = load_scene(scene_directory)
            scene_directory = (scene_directory / scene_document["sidecars"]["native_manifest"]).parent
        runtime_contract = sorting_runtime_contract(scene=scene_directory)
        add_group("settings", [ROOT / name for name in runtime_contract["runtime_settings"]["inputs"]],
                  {"effective": runtime_contract["runtime_settings"]["effective"]})
    required_sdk = [sdk / "VERSION", sdk / "python.sh", sdk / "setup_python_env.sh", sdk / "kit/libcarb.so", sdk / "kit/kit"]
    for extension in ("omni.physx", "omni.physx.foundation", "omni.physx.cooking", "omni.physx.gpu"):
        matches = sorted((sdk / "extscache").glob(extension + "-*/bin/*.so"))
        if not matches:
            raise FileNotFoundError("selected SDK PhysX plugin is missing: " + extension)
        required_sdk.extend(matches)
        required_sdk.extend((sdk / "extscache").glob(extension + "-*/config/extension.toml"))
    required_sdk.extend((sdk / "apps").glob("*.kit"))
    add_group("physics", [ROOT / "tools/run_isaac_python.sh", *required_sdk])
    driver = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True, check=True, timeout=10.)
    devices = sorted(line.strip() for line in driver.stdout.splitlines() if line.strip())
    if not devices:
        raise RuntimeError("NVIDIA driver identity is unavailable")
    groups["driver"] = {"files": {}, "metadata": {"gpu_driver_records": devices,
        "selected_gpu": os.environ.get("SIM_GPU", "0"), "system_driver_binary_archive": "external_dependency"}}
    scene_manifest = scene_manifest or os.environ.get("FEDE_EAL_SCENE_MANIFEST")
    if scene_manifest:
        path = Path(scene_manifest).resolve()
        if path.is_dir():
            path /= "scene_manifest.json"
        manifest = load_scene(path)
        if manifest["task"]["id"] != task:
            raise ValueError("runtime identity scene/task mismatch")
        # Logical keys intentionally do not include the output directory.
        names = [manifest["scene_spec_path"], manifest["sidecars"]["initialization"]]
        settings_name = str(Path(manifest["sidecars"]["native_manifest"]).parent / "settings.toml")
        if (path.parent / settings_name).is_file():
            names.append(settings_name)
        files = {name: file_sha256(path.parent / name) for name in names}
        groups["scene_runtime"] = {"files": {"scene/" + name: digest for name, digest in files.items()},
            "metadata": {"scene_content_hash": manifest["scene_content_hash"],
                         "initialization_spec_hash": manifest["initialization_spec_hash"]}}
        locators.update({"scene/" + name: str(path.parent / name) for name in files})
    return {"task": task, "groups": groups, "locators": locators,
            "versions": {name: canonical_hash(value) for name, value in groups.items()}}


def source_versions(task, scene_manifest=None):
    return execution_identity(task, scene_manifest)["versions"]


def archive_execution_identity(identity, output):
    """Copy selected runtime bytes by hash; no external symlinks masquerade as closure."""
    import shutil

    from .contracts import file_sha256

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for group in identity["groups"].values():
        for logical, digest in group["files"].items():
            if logical in records:
                continue
            source = Path(identity["locators"][logical])
            target = output / "files" / digest.removeprefix("sha256:")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(source, target)
            if file_sha256(source) != digest or file_sha256(target) != digest:
                raise ValueError("runtime dependency changed while archiving: " + logical)
            records[logical] = {"sha256": digest, "archive_path": str(target.relative_to(output)),
                                "source_locator": str(source)}
    index = {"schema": "fede.eal.runtime_dependency_index.v1", "files": records,
             "versions": identity["versions"], "groups": identity["groups"],
             "self_contained_runtime": False,
             "limitations": ["Selected inputs are archived; OS/driver installation remains external",
                             "Native execution still resolves installed paths; offline runtime resolver is not implemented"]}
    write_new_json(output / "index.json", index)
    return index


def verify_worker_identity(output, expected):
    """Use the worker's captured pre/post identity; never synthesize its versions."""
    from .contracts import canonical_hash, file_sha256

    output = Path(output)
    started = json.loads((output / "worker_identity.json").read_text())
    finished = json.loads((output / "worker_identity_verification.json").read_text())
    source = json.loads((output / "source_verification.json").read_text())
    if started["versions"] != expected or not finished.get("unchanged") or not source.get("unchanged"):
        raise ValueError("worker implementation or selected runtime versions changed")
    if finished.get("versions") != expected:
        raise ValueError("worker final versions do not match its execution request")
    index = json.loads((output / "runtime_dependencies/index.json").read_text())
    if (index["versions"] != expected or index["groups"] != started["groups"]
            or {name: canonical_hash(group) for name, group in index["groups"].items()} != expected):
        raise ValueError("worker runtime archive versions differ")
    declared = {logical: digest for group in index["groups"].values() for logical, digest in group["files"].items()}
    if {logical: item["sha256"] for logical, item in index["files"].items()} != declared:
        raise ValueError("worker runtime archive closure differs from selected groups")
    for logical, item in index["files"].items():
        from .contracts import logical_path
        relative = logical_path(item["archive_path"])
        archived = output / "runtime_dependencies" / relative
        current = output / "runtime_dependencies"
        for part in Path(relative).parts:
            current /= part
            if current.is_symlink():
                raise ValueError("worker runtime archive contains symlink")
        if archived.is_symlink() or not archived.is_file() or file_sha256(archived) != item["sha256"]:
            raise ValueError("worker runtime archive corrupt: " + logical)
    return started["versions"]


def terminate_owned_process_group(process, *, grace_s=2.):
    """Stop only this launched process group, including descendants on timeout."""
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, grace_s)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=max(.01, wait))
        except subprocess.TimeoutExpired:
            continue
        # The group can outlive its parent; SIGKILL any remaining own children.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return
    raise RuntimeError("owned native process group failed to stop")


@contextmanager
def _interruptible_supervisor():
    """Translate termination signals into cleanup while owning a subprocess."""
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        def interrupted(signum, frame):
            raise InterruptedError("scene supervisor interrupted by signal " + str(signum))
        for signum in (signal.SIGTERM, signal.SIGINT):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, interrupted)
    try:
        yield
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def provider_wait_excluded(budget):
    return (budget or {}).get("provider_wait_policy") == {"mode": "exclude_from_execution_wall_v1"}


def measured_provider_wait(output, budget, beginning, ending):
    """Only a valid, frozen opt-in provider clock can extend a work deadline."""
    if not provider_wait_excluded(budget):
        return 0.
    from ..provider_wait_clock import read_provider_wait_clock
    from ..schema import sha256
    # Historical phase boundaries may precede the latest completed interval.
    # Verify the clock against current time, then clip to the requested phase.
    reading = read_provider_wait_clock(output, sha256(budget), now=max(time.monotonic(),ending),
        beginning=beginning, ending=ending)
    return reading["provider_wait_seconds"] if reading.get("valid") is True else 0.


def phase_watchdog_deadline(output, budget, *, origin, now):
    """Read atomic worker boundaries without allowing a phase to borrow time."""
    import math

    from ..schema import sha256

    output = Path(output)
    digest = sha256(budget)
    start_path, end_path = output / "budget_policy_start.json", output / "budget_policy_end.json"
    if end_path.exists() and not start_path.exists():
        raise ValueError("finalization boundary has no physical policy start")
    grace = budget["watchdog_grace_seconds"]
    if not start_path.exists():
        return "setup", origin + budget["setup_wall_seconds"] + grace + measured_provider_wait(output,budget,origin,now)
    start = json.loads(start_path.read_text())
    beginning = start.get("policy_started_monotonic")
    if (start.get("budget_hash") != digest or type(beginning) not in (float, int)
            or not math.isfinite(beginning) or not origin <= beginning <= now + .01):
        raise ValueError("invalid frozen policy phase boundary")
    setup_deadline = origin + budget["setup_wall_seconds"] + grace + measured_provider_wait(output,budget,origin,beginning)
    if beginning > setup_deadline:
        return "setup", setup_deadline
    if not end_path.exists():
        return "policy", beginning + budget["policy_wall_seconds"] + grace + measured_provider_wait(output,budget,beginning,now)
    end = json.loads(end_path.read_text())
    finishing = end.get("finalize_started_monotonic")
    if (end.get("budget_hash") != digest or type(finishing) not in (float, int)
            or not math.isfinite(finishing) or not beginning <= finishing <= now + .01):
        raise ValueError("invalid frozen finalization phase boundary")
    policy_deadline = beginning + budget["policy_wall_seconds"] + grace + measured_provider_wait(output,budget,beginning,finishing)
    if finishing > policy_deadline:
        return "policy", policy_deadline
    return "finalize", finishing + budget["finalize_wall_seconds"] + grace + measured_provider_wait(output,budget,finishing,now)


def supervise_process(command, *, output, deadline, log_name, env=None, cwd=None,
                      phase_budget=None, phase_origin=None, phase_root=None):
    """Bound work and stop its own group on deadline or supervisor interruption."""
    output = Path(output)
    process, timed_out = None, False
    now = time.monotonic()
    phase_origin = now if phase_origin is None else phase_origin
    clock_root = phase_root or output
    remaining = deadline + measured_provider_wait(clock_root,phase_budget,phase_origin,now) - now
    if remaining <= 0:
        raise TimeoutError("scene deadline exhausted before subprocess launch")
    cleanup_reserve = min(2., remaining * .1)
    with (output / log_name).open("xb") as log, _interruptible_supervisor():
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            from ..native_certification import process_identity
            try:
                launched_identity = process_identity(process.pid)
            except FileNotFoundError:
                launched_identity = None
            write_new_json(output / "process.json", {"pid": process.pid, "command": command,
                "identity": launched_identity, "cleanup_reserve_s": cleanup_reserve, "owned_process_group": process.pid})
            try:
                if phase_budget is None:
                    code = process.wait(timeout=max(.001, deadline - cleanup_reserve - time.monotonic()))
                else:
                    while True:
                        now = time.monotonic()
                        phase, phase_deadline = phase_watchdog_deadline(phase_root or output, phase_budget,
                            origin=phase_origin, now=now)
                        waited = measured_provider_wait(clock_root,phase_budget,phase_origin,now)
                        effective = min(deadline + waited - cleanup_reserve, phase_deadline)
                        if now >= effective:
                            write_new_json(output / "watchdog_stop.json", {"phase": phase,
                                "reason": "frozen_phase_deadline" if effective == phase_deadline else "total_process_deadline",
                                "deadline_monotonic": effective, "observed_monotonic": now,
                                **({"provider_wait_seconds": waited,
                                    "active_process_seconds": max(0.,now-phase_origin-waited)}
                                   if provider_wait_excluded(phase_budget) else {})})
                            raise subprocess.TimeoutExpired(command, effective - phase_origin)
                        try:
                            code = process.wait(timeout=min(.5, effective - now))
                            break
                        except subprocess.TimeoutExpired:
                            continue
            except subprocess.TimeoutExpired:
                timed_out = True
                terminate_owned_process_group(process, grace_s=min(.5, cleanup_reserve / 2))
                code = process.returncode
        except BaseException:
            if process is not None:
                terminate_owned_process_group(process, grace_s=min(.5, cleanup_reserve / 2))
            raise
    return code, timed_out


def validate_execution_binding(value, *, episode_context=None):
    """Validate provenance separately from a task's physical target work order."""
    if value is None:
        return None
    hashes = {"agent_bundle_hash", "program_bundle_hash", "case_hash", "protocol_hash", "budget_hash"}
    fields = hashes | {"physical_episode_id", "execution_role"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("execution_binding requires only the complete frozen identity fields")
    for key in hashes:
        item = value[key]
        if key == "agent_bundle_hash" and item is None:
            continue
        if (not isinstance(item, str) or len(item) != 71 or not item.startswith("sha256:")
                or any(c not in "0123456789abcdef" for c in item[7:])):
            raise ValueError("invalid frozen execution identity: " + key)
    for key in ("physical_episode_id", "execution_role"):
        if not isinstance(value[key], str) or not value[key] or len(value[key]) > 256:
            raise ValueError("invalid execution_binding " + key)
    if episode_context and value["physical_episode_id"] != episode_context.get("episode_id"):
        raise ValueError("execution_binding physical root differs from episode_context")
    return copy.deepcopy(value)


def last_native_prefix(output):
    """Bounded read of the first begin and last committed one-tick edge.

    This is a supervisor progress receipt, never a replacement for a sealed
    trajectory. Continuity is an invariant of the frozen native trace writer.
    """
    journal = Path(output) / "native_edges.jsonl"
    if not journal.is_file():
        return {"last_reliable_tick": None, "native_action_count": 0,
                "native_action_count_source": "unavailable_not_confirmed_zero", "trace_prefix_training_valid": False}
    from ..native_edge_progress import is_compressed, progress
    if is_compressed(journal):
        try:
            value = progress(journal, verify=True)
            count = value.get("observed_ticks")
            return {**value, "last_reliable_tick": value["observed_last_tick"],
                "native_action_count": count if type(count) is int and count >= 0 else 0,
                "native_action_count_source": "verified_compressed_durable_tick_span" if count is not None else "unavailable_not_confirmed_zero"}
        except (ValueError, OSError, KeyError) as error:
            return {"last_reliable_tick": None, "native_action_count": 0,
                "native_action_count_source": "durability_verification_failed_count_unknown",
                "progress_validation_error": str(error), "trace_prefix_training_valid": False}
    limit = 8 * 1024 * 1024
    size = journal.stat().st_size
    boundary, durability = size, None
    marker = journal.with_name(journal.name + ".durability.json")
    if marker.exists():
        # Visible periodic-buffer bytes are not a durable progress attestation.
        # Verify the watermark with bounded memory, then inspect only its prefix.
        import hashlib

        try:
            durability = json.loads(marker.read_text())
            boundary = durability["durable_offset"]
            if (durability.get("schema") != "logistics.native_edge.durability.v1"
                    or durability.get("mode") != "periodic_fsync"
                    or type(boundary) is not int or not 0 <= boundary <= size
                    or type(durability.get("record_count")) is not int
                    or durability["record_count"] < 0):
                raise ValueError("invalid native journal durability watermark")
            checksum, row_count, last_byte = hashlib.sha256(), 0, b""
            with journal.open("rb") as stream:
                remaining = boundary
                while remaining:
                    block = stream.read(min(1024 * 1024, remaining))
                    if not block:
                        raise ValueError("durable journal prefix is shorter than watermark")
                    checksum.update(block)
                    row_count += block.count(b"\n")
                    last_byte, remaining = block[-1:], remaining - len(block)
            if ((boundary and last_byte != b"\n")
                    or checksum.hexdigest() != durability["prefix_sha256"]
                    or row_count != durability["record_count"]):
                raise ValueError("durable native journal checksum/count/line boundary mismatch")
        except (ValueError, UnicodeDecodeError, KeyError, TypeError) as exc:
            return {"last_reliable_tick": None, "native_action_count": 0,
                "native_action_count_source": "durability_verification_failed_count_unknown",
                "progress_validation_error": str(exc), "journal_bytes": size,
                "trace_prefix_training_valid": False}
    durability_info = ({"durability_verified": True, "durable_journal_bytes": boundary,
                        "unknown_tail_bytes": size - boundary} if durability else {})
    with journal.open("rb") as stream:
        first_line = stream.readline(min(limit, boundary))
        stream.seek(max(0, boundary - limit))
        tail = stream.read(min(limit, boundary))
    try:
        first = json.loads(first_line)
    except (ValueError, UnicodeDecodeError):
        first = {}
    last = None
    for line in reversed(tail.splitlines()):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if row.get("phase") == "commit":
            last = row
            break
    if first.get("phase") != "begin" or last is None:
        return {"last_reliable_tick": None, "native_action_count": 0,
                "native_action_count_source": "no_committed_durable_edge_count_unknown" if durability else "unavailable_not_confirmed_zero",
                "journal_bytes": size, **durability_info, "trace_prefix_training_valid": False}
    begin, end = first.get("physics_tick"), last.get("physics_tick_end")
    if durability and durability.get("last_committed_physics_tick") != end:
        return {"last_reliable_tick": None, "native_action_count": 0,
            "native_action_count_source": "durability_verification_failed_count_unknown",
            "progress_validation_error": "durable native journal tick mismatch",
            "journal_bytes": size, **durability_info, "trace_prefix_training_valid": False}
    count = end - begin if type(begin) is int and type(end) is int and end >= begin else 0
    return {"last_reliable_tick": end, "native_action_count": count, "journal_bytes": size, **durability_info,
        "native_action_count_source": "contiguous_tick_span_under_frozen_one_tick_native_writer" + ("_within_verified_durable_prefix" if durability else ""),
        "trace_prefix_training_valid": False}


def supervisor_terminal_result(output, request, lifecycle):
    """Authoritative termination/registration only; physical verdict stays unknown."""
    from .contracts import file_sha256
    binding = validate_execution_binding(request.get("execution_binding"),
        episode_context=request.get("episode_context")) or {}
    progress = last_native_prefix(output)
    program = request.get("cap_program")
    return {"schema": "fede.eal.supervisor_termination.v1", **binding,
        "execution_binding": binding, "execution_binding_authority": "supervisor_registered_only_worker_terminal_receipt_missing",
        "journal_policy": request.get("journal_policy") or {"mode": "per_record_fsync"},
        "native_request_ref": "native_request.json", "native_request_sha256": file_sha256(Path(output) / "native_request.json"),
        "termination_receipt": lifecycle, "execution_complete": False,
        "status": "failed", "failure_class": "budget_exhausted" if lifecycle["timed_out"] else "dependency_error",
        "reason": "native process did not commit a receipt", "task_success": None,
        "terminated": False, "truncated": True, "termination_reason": "outer_watchdog" if lifecycle["timed_out"] else "worker_exit_without_receipt",
        "offline_task_outcome": {"status": "unknown", "task_success": None, "truncated": True},
        "native_execution_verification_status": "unavailable", **progress,
        "levels": {"V3": {"measurements": {"actions": progress["native_action_count"]}}},
        "data_engine_program": {"program_sha256": file_sha256(program), "identity_source": "submitted_source_not_terminal_worker_attestation"} if program else None}


@timing_span("native.attempt", category="native_orchestration")
def run_native_attempt(scene_manifest, output, *, actions=None, policy=None, reference=False,
                       source=None, checkpoint=None, max_actions=None, timeout_s=None,
                       mode=None, qualification_receipt=None, expected_versions=None, expected_runtime_settings=None,
                       agent_profile="offline_data_engine", cap_program=None, cap_generate=False,
                       cap_model="gpt-6.1-sol", cap_effort="medium", cap_generation_timeout_s=600.,
                       effective_budget=None, budget_hash=None, work_order=None, episode_context=None,
                       agent_integration=None, execution_binding=None, journal_policy=None, journal_codec="jsonl",
                       sorting_history="legacy_json_v1", sorting_journal_codec="jsonl", research_protocol=None,
                       timing_context=None, native_visual_capture=None):
    """Run one new process. A failed shutdown cannot produce a passed receipt."""
    from ..cap_bridge import validate_agent_profile
    from ..information_access import information_contract
    from ..native_budget import request_budget_fields, validate_journal_policy
    from ..native_journal_codec import validate_journal_codec
    from ..native_history_stream import validate_sorting_history
    from ..native_visual_capture import recording_profile, ENVIRONMENT_VARIABLE as visual_environment_variable
    if native_visual_capture is not None and (
            not isinstance(native_visual_capture, dict) or set(native_visual_capture) != {"period_s"}):
        raise ValueError("native_visual_capture requires only a frozen period_s")
    visual_profile = recording_profile(native_visual_capture["period_s"] if native_visual_capture else None)
    validate_agent_profile(agent_profile)
    if research_protocol is not None:
        from ..research_protocol import validate_research_protocol
        research_protocol = validate_research_protocol(research_protocol,
            plan_hash=(agent_integration or {}).get("plan_hash"))
    execution_binding = validate_execution_binding(execution_binding, episode_context=episode_context)
    journal_policy = validate_journal_policy(journal_policy)
    journal_codec = validate_journal_codec(journal_codec)
    sorting_history = validate_sorting_history(sorting_history)
    if sorting_journal_codec not in {"jsonl", "compact_delta_v1", "zstd_rows_v1"}:
        raise ValueError("unsupported sorting native journal codec")
    if agent_integration is not None:
        from ..comparison_campaign import verify_agent_sources
        verify_agent_sources(agent_integration)
        if agent_integration.get("agent_profile") != agent_profile:
            raise ValueError("agent attachment and native request have different information profiles")
    if episode_context is not None:
        if not isinstance(episode_context, dict) or set(episode_context) - {
                "episode_id", "execution_seed", "agent_seed", "seed", "repetition", "split"}:
            raise ValueError("episode_context may only bind episode identity, seeds and repetition")
        for key in ("execution_seed", "agent_seed", "seed", "repetition"):
            if key in episode_context and (type(episode_context[key]) is not int or episode_context[key] < 0):
                raise ValueError("episode_context requires a nonnegative integer " + key)
    budget_fields = request_budget_fields({"effective_budget": effective_budget,
        "budget_hash": budget_hash, **({"max_actions": max_actions} if max_actions is not None else {})})
    if effective_budget is not None:
        if timeout_s is not None and timeout_s < effective_budget["process_wall_seconds"]:
            raise ValueError("outer timeout is lower than frozen setup/policy/finalize watchdog")
        timeout_s = effective_budget["process_wall_seconds"] if timeout_s is None else timeout_s
        max_actions = effective_budget["native_commands"]
        cap_generation_timeout_s = effective_budget["provider_timeout_seconds"]
    else:
        timeout_s = 14400. if timeout_s is None else timeout_s
        max_actions = 30000 if max_actions is None else max_actions
    if (cap_program or cap_generate) and (agent_profile != "offline_data_engine" or reference or policy or actions):
        raise ValueError("CaP programs require offline_data_engine and cannot mix with other controls")
    started = time.monotonic()
    if timeout_s <= 0:
        raise TimeoutError("native request deadline exhausted before launch")
    manifest = load_scene(scene_manifest)
    if manifest["task"]["id"] != "tote_exchange" and journal_codec != "jsonl":
        raise ValueError("compressed contact journal is currently supported only by the tote backend")
    if manifest["task"]["id"] != "logistics_sorting" and sorting_history != "legacy_json_v1":
        raise ValueError("streaming sorting history requires the sorting backend")
    actual_versions = source_versions(manifest["task"]["id"], scene_manifest)
    if expected_versions is not None and actual_versions != expected_versions:
        raise ValueError("selected runtime versions differ before native launch")
    expected_versions = actual_versions if expected_versions is None else expected_versions
    if qualification_receipt is not None:
        from .generator import load_qualification
        cached = load_qualification(qualification_receipt, manifest, versions=expected_versions)
        expected_runtime_settings = cached["metadata"]["runtime_settings_hash"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene_manifest = Path(scene_manifest).resolve()
    if scene_manifest.is_dir():
        scene_manifest /= "scene_manifest.json"
    request = {"scene_manifest": str(scene_manifest), "task": manifest["task"]["id"],
        "output": str(output), "actions": str(Path(actions).resolve()) if actions else None,
        "policy": policy, "reference": reference,
        "agent_profile": agent_profile, "information_contract": information_contract(agent_profile),
        "condition_id": information_contract(agent_profile)["condition_id"],
        "cap_program": str(Path(cap_program).resolve()) if cap_program else None,
        "cap_generate": bool(cap_generate), "cap_model": cap_model, "cap_effort": cap_effort,
        "cap_generation_timeout_s": cap_generation_timeout_s, "source": str(Path(source).resolve()) if source else None,
        "checkpoint": checkpoint, "max_actions": max_actions,
        **budget_fields, "work_order": copy.deepcopy(work_order), "episode_context": copy.deepcopy(episode_context),
        "execution_binding": execution_binding,
        "journal_policy": journal_policy,
        "journal_codec": journal_codec,
        "sorting_history": sorting_history,
        "sorting_journal_codec": sorting_journal_codec,
        "native_visual_capture": visual_profile,
        "agent_integration": copy.deepcopy(agent_integration),
        "expected_versions": expected_versions, "expected_runtime_settings": expected_runtime_settings,
        "qualification_receipt": str(Path(qualification_receipt).resolve()) if qualification_receipt else None,
        "mode": mode or ("replay" if source else "attempt")}
    if research_protocol is not None:
        from ..research_protocol import research_actor_request
        from ..schema import sha256
        request.update(research_protocol=research_protocol,
                       research_protocol_hash=sha256(research_protocol))
        research_actor_request(request)
    write_new_json(output / "native_request.json", request)
    command = [str(ROOT / "tools/run_isaac_python.sh"), str(ROOT / "tools/run_eal_scene_native.py"),
               "--request", str(output / "native_request.json")]
    env = dict(os.environ)
    # Output capture is an explicit request binding, never an unrecorded
    # inherited switch from an operator shell or a concurrent campaign.
    env.pop(visual_environment_variable, None)
    if visual_profile["period_s"] is not None:
        env[visual_environment_variable] = str(visual_profile["period_s"])
    env["HOMEBODY_KIT_CACHE_ROOT"] = str(ROOT / "runs/test/eal_procedural_native_runtime")
    env["HOMEBODY_ISAAC_RUNTIME_ROOT"] = str(ROOT / "runs/test/eal_procedural_native_runtime/tmp")
    env["PYTHONUNBUFFERED"] = "1"
    env["FEDE_EAL_SCENE_MANIFEST"] = str(scene_manifest)
    env["FEDE_TOTE_POLICY_TRACE_DIR"] = str(output / "controller_trace")
    env["FEDE_EAL_PROVIDER_TRACE_DIR"] = str(output / "provider_usage")
    # Operational IDs stay outside task/program contracts and are passed in
    # this child's environment, never via process-global actor configuration.
    allowed_timing_ids = {"campaign_id", "round_id", "task_id", "candidate_id", "purpose",
        "agent", "robot", "physical_episode_id", "parent_span_id", "span_id"}
    if timing_context is not None and not isinstance(timing_context, dict):
        raise TypeError("native timing_context must be an operational ID mapping")
    child_timing = {key: value for key, value in (timing_context or {}).items()
                    if key in allowed_timing_ids and isinstance(value, (str, int, float, bool, type(None)))}
    child_timing.setdefault("task_id", manifest["task"]["id"])
    child_timing.setdefault("robot", (manifest.get("embodiment") or {}).get("id"))
    child_timing.setdefault("purpose", request["mode"])
    if execution_binding:
        child_timing.setdefault("physical_episode_id", execution_binding.get("physical_episode_id"))
    env["FEDE_TIMING_DIR"] = str(output / "timing")
    env["FEDE_TIMING_CONTEXT_JSON"] = json.dumps(child_timing)
    phase_options = ({"phase_budget": budget_fields["effective_budget"], "phase_origin": started,
                      "phase_root": output} if budget_fields else {})
    with timing_span("native.worker_process", category="native_orchestration") as measured:
        if measured["span_id"]:
            child_timing["parent_span_id"] = measured["span_id"]
            env["FEDE_TIMING_CONTEXT_JSON"] = json.dumps(child_timing)
        code, timed_out = supervise_process(command, output=output, deadline=started + timeout_s,
            log_name="native.log", env=env, cwd=ROOT, **phase_options)
    worker_finished = time.monotonic()
    lifecycle = {"exit_code": code, "timed_out": timed_out, "wall_seconds": time.monotonic() - started,
                 "process_mode": "independent_process"}
    if provider_wait_excluded(effective_budget):
        waited = measured_provider_wait(output,effective_budget,started,worker_finished)
        lifecycle.update(provider_wait_seconds=waited,
            active_wall_seconds=max(0.,worker_finished-started-waited),
            wall_accounting="measured_execution_excludes_provider_wait_v1")
    write_new_json(output / "lifecycle.json", lifecycle)
    receipt_path = output / "native_receipt.json"
    if receipt_path.is_file():
        result = json.loads(receipt_path.read_text())
    else:
        result = supervisor_terminal_result(output, request, lifecycle)
        write_new_json(output / "supervisor_terminal_receipt.json", result)
    result["lifecycle"] = lifecycle
    from ..native_certification import clear_native_certificate, commit_native_certificate
    clear_native_certificate(result, reason="independent native lifecycle/evidence verification pending")
    finalization = {"exit_code": None, "timed_out": False, "status": "not_run"}
    if code != 0 or timed_out:
        result.update(status="failed", failure_class="budget_exhausted" if timed_out else "dependency_error")
    elif receipt_path.is_file():
        directory = output / "finalization"
        directory.mkdir(exist_ok=False)
        finalization_started = time.monotonic()
        try:
            verification_env = dict(os.environ)
            verification_env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + verification_env.get("PYTHONPATH", "")
            with timing_span("native.verifier_process", category="native_verification") as measured:
                verifier_timing = {**child_timing, "purpose": "native_verification"}
                if measured["span_id"]:
                    verifier_timing["parent_span_id"] = measured["span_id"]
                verification_env["FEDE_TIMING_DIR"] = str(output / "timing")
                verification_env["FEDE_TIMING_CONTEXT_JSON"] = json.dumps(verifier_timing)
                final_code, final_timeout = supervise_process(
                    [sys.executable, "-m", "fede.eal.native_certification", "--finalize", str(output)],
                    output=directory, deadline=(started + timeout_s if provider_wait_excluded(effective_budget)
                        else min(started + timeout_s,
                            time.monotonic() + effective_budget["finalize_wall_seconds"] if effective_budget is not None else started + timeout_s)),
                    log_name="verification.log", env=verification_env, cwd=ROOT, **phase_options)
            finalization = {"exit_code": final_code, "timed_out": final_timeout,
                            "status": "completed" if final_code == 0 and not final_timeout else "failed"}
            if final_code == 0 and not final_timeout:
                result = json.loads((directory / "candidate_result.json").read_text())
                from .contracts import file_sha256
                finalization["candidate_result_sha256"] = file_sha256(directory / "candidate_result.json")
            else:
                result.update(status="failed", failure_class="budget_exhausted" if final_timeout else "dependency_error",
                              reason="native evidence verification did not complete within the request budget")
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError) as exc:
            finalization.update(status="failed", timed_out=isinstance(exc, TimeoutError))
            result.update(status="failed", failure_class="budget_exhausted" if isinstance(exc, TimeoutError) else "dependency_error",
                          reason="native evidence verification: " + str(exc))
        finalization["wall_seconds"] = time.monotonic() - finalization_started
        if provider_wait_excluded(effective_budget):
            waited = measured_provider_wait(output,effective_budget,finalization_started,time.monotonic())
            finalization.update(provider_wait_seconds=waited,
                active_wall_seconds=max(0.,finalization["wall_seconds"]-waited))
        write_new_json(directory / "lifecycle.json", finalization)
    if effective_budget is not None and (output / "budget_policy_start.json").is_file():
        phase_start = json.loads((output / "budget_policy_start.json").read_text())
        native_phase_result = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        policy_seconds = native_phase_result.get("native_budget_enforcement", {}).get("policy_wall_seconds")
        if (type(policy_seconds) in (int, float) or provider_wait_excluded(effective_budget)
                and (output / "budget_policy_end.json").is_file()):
            if provider_wait_excluded(effective_budget):
                # The guard reports active policy time under this opt-in mode.
                # Subtracting it from raw wall would misclassify all network
                # waits as finalization. Use the actual physical phase markers.
                finish_path = output / "budget_policy_end.json"
                if not finish_path.is_file():
                    raise ValueError("wait-excluded native finalization requires a measured end boundary")
                beginning = phase_start["policy_started_monotonic"]
                finishing = json.loads(finish_path.read_text())["finalize_started_monotonic"]
                completed = time.monotonic()
                setup_wait = measured_provider_wait(output,effective_budget,started,beginning)
                policy_wait = measured_provider_wait(output,effective_budget,beginning,finishing)
                finalize_wait = measured_provider_wait(output,effective_budget,finishing,completed)
                phases = {"budget_hash": budget_fields["budget_hash"],
                    "setup_wall_seconds": max(0.,phase_start["setup_wall_seconds"]-setup_wait),
                    "policy_wall_seconds": max(0.,finishing-beginning-policy_wait),
                    "finalize_wall_seconds": max(0.,completed-finishing-finalize_wait),
                    "raw_policy_wall_seconds": finishing-beginning,
                    "raw_finalize_wall_seconds": completed-finishing,
                    "provider_wait_seconds": {"setup":setup_wait,"policy":policy_wait,"finalize":finalize_wait},
                    "wall_accounting":"measured_execution_excludes_provider_wait_v1"}
            else:
                native_finalize = max(0., worker_finished - phase_start["policy_started_monotonic"] - policy_seconds)
                phases = {"budget_hash": budget_fields["budget_hash"],
                    "setup_wall_seconds": phase_start["setup_wall_seconds"], "policy_wall_seconds": policy_seconds,
                    "finalize_wall_seconds": native_finalize + finalization.get("wall_seconds", 0.)}
            write_new_json(output / "budget_phase_timings.json", phases)
            from .contracts import file_sha256
            result["budget_phase_timings_ref"] = "budget_phase_timings.json"
            result["budget_phase_timings_sha256"] = file_sha256(output / "budget_phase_timings.json")
            if phases["finalize_wall_seconds"] > effective_budget["finalize_wall_seconds"]:
                result.update(status="failed", failure_class="budget_exhausted", reason="native evidence finalization exceeded frozen phase budget")
    commit_native_certificate(output, request, result, finalization_lifecycle=finalization)
    write_new_json(output / "result.json", result)
    timing = get_timing_recorder()
    if timing is not None:
        timing.flush()
    return result


def capture_runtime_settings(request, output):
    """Bind declared runtime setting keys before probe/policy control begins."""
    import carb

    from .contracts import canonical_hash

    keys = (
        "/app/viewport/grid/enabled", "/persistent/app/viewport/displayOptions",
        "/physics/cudaDevice", "/physics/physxDispatcher", "/physics/enableCCD",
        "/physics/maxNumberOfPhysXThreads", "/physics/fabricEnabled",
        "/app/player/useFixedTimeStepping", "/rtx/rendermode", "/rtx/post/tonemap/op",
        "/rtx/post/dlss/execMode", "/rtx/post/histogram/enabled", "/rtx/post/aa/autoExposureMode",
        "/rtx/post/aa/exposure", "/rtx/post/aa/exposureMultiplier", "/rtx/ecoMode/enabled",
        "/rtx/post/motionblur/enabled", "/rtx-transient/dlssg/enabled",
    )
    settings = carb.settings.get_settings()
    values = {key: settings.get(key) for key in keys}
    document = {"scope": "declared_physics_and_observation_settings_keys", "values": values}
    document["sha256"] = canonical_hash(document)
    output = Path(output) / "worker_runtime_settings.json"
    if output.exists():
        if json.loads(output.read_text()) != document:
            raise ValueError("runtime settings changed between initializations")
    else:
        write_new_json(output, document)
    if request.get("expected_runtime_settings") not in (None, document["sha256"]):
        raise ValueError("runtime settings do not match the certified initialization")
    return document


def _bind_native_evidence(receipt, output):
    from .contracts import file_sha256
    for path in sorted(Path(output).rglob("*")):
        if path.is_symlink():
            raise ValueError("qualification evidence may not contain symlinks")
        if path.is_file():
            receipt["evidence"][str(path.relative_to(Path(output).parent))] = file_sha256(path)
    return receipt


def run_render_review(scene, output, *, deadline, expected_versions):
    """Separate native RGB-health session; does not certify artistic fidelity."""
    from .contracts import file_sha256

    output = Path(output)
    supervisor = output / "render_supervisor"
    supervisor.mkdir(parents=True, exist_ok=False)
    target = output / "render_review"
    command = [str(ROOT / "tools/run_isaac_python.sh"), str(ROOT / "tools/render_eal_scene_review.py"),
               "--scene-manifest", str(Path(scene).resolve()), "--output", str(target)]
    env = dict(os.environ, PYTHONUNBUFFERED="1", FEDE_EAL_SCENE_MANIFEST=str(Path(scene).resolve()),
               HOMEBODY_KIT_CACHE_ROOT=str(ROOT / "runs/test/eal_procedural_native_runtime"),
               HOMEBODY_ISAAC_RUNTIME_ROOT=str(ROOT / "runs/test/eal_procedural_native_runtime/tmp"))
    code, timed_out = supervise_process(command, output=supervisor, deadline=deadline,
                                        log_name="render.log", env=env, cwd=ROOT)
    write_new_json(supervisor / "lifecycle.json", {"exit_code": code, "timed_out": timed_out})
    if code != 0 or timed_out or not (target / "render_review.json").is_file():
        return {"status": "failed", "scope": "render_health",
                "failure_class": "budget_exhausted" if timed_out else "dependency_error"}
    report = json.loads((target / "render_review.json").read_text())
    manifest = load_scene(scene)
    if (report.get("scope") != "render_health" or report.get("scene_content_hash") != manifest["scene_content_hash"]
            or source_versions(manifest["task"]["id"], scene) != expected_versions):
        raise ValueError("render health review identity differs from qualification")
    if not report.get("frames"):
        raise ValueError("render health review has no native frames")
    from .contracts import logical_path
    for frame in report["frames"]:
        path = target / logical_path(frame["path"])
        if path.is_symlink() or file_sha256(path) != frame["sha256"]:
            raise ValueError("render review frame is missing or changed")
    return {"status": report["status"], "scope": "render_health", "scene_content_hash": manifest["scene_content_hash"],
            "evidence_ref": "native/render_review/render_review.json",
            "industrial_visual_review": report.get("industrial_visual_review", "not_reviewed")}


def native_qualifier(scene, output, receipt, *, timeout_s, effective_budget=None, budget_hash=None,
                     work_order=None, episode_context=None, journal_codec="jsonl", sorting_history="legacy_json_v1"):
    """Worker-bound render health, full witness and independent cold initialization."""
    from ..tote_replay import _compare
    from .contracts import canonical_hash

    output = Path(output)
    started, deadline = time.monotonic(), time.monotonic() + timeout_s
    receipt = copy.deepcopy(receipt)
    manifest = load_scene(scene)
    task = manifest["task"]["id"]
    expected_versions = source_versions(task, scene)
    if receipt["versions"] and receipt["versions"] != expected_versions:
        raise ValueError("qualification requested with stale runtime versions")
    receipt["versions"] = {}
    counts = {"reserved_initializations": 3, "actual_initializations": 0, "witnesses_started": 0,
              "render_sessions_started": 1}
    receipt.setdefault("metadata", {})["native_execution_counts"] = counts
    receipt.update(status="failed", failure_class="feasibility_unknown")
    try:
        review = run_render_review(scene, output, deadline=deadline, expected_versions=expected_versions)
        receipt["metadata"]["render_health"] = review
        if review.get("status") != "passed":
            receipt["failure_class"] = review.get("failure_class", "feasibility_unknown")
            receipt["timings"]["native_qualification_wall_s"] = time.monotonic() - started
            return _bind_native_evidence(receipt, output)
        counts.update(actual_initializations=None, witnesses_started=1)
        result = run_native_attempt(scene, output / "witness", reference=True,
            timeout_s=max(0., deadline - time.monotonic()), mode="qualification", expected_versions=expected_versions,
            effective_budget=effective_budget, budget_hash=budget_hash, work_order=work_order,
            episode_context=episode_context, journal_codec=journal_codec, sorting_history=sorting_history)
        receipt["failure_class"] = result.get("failure_class") or "feasibility_unknown"
        counts["actual_initializations"] = result.get("native_initializations")
        receipt["privileged_inputs_used"] = result.get("privileged_inputs_used", [])
        if result.get("worker_versions") == expected_versions:
            receipt["versions"] = copy.deepcopy(result["worker_versions"])
        if result.get("worker_runtime_settings_hash"):
            receipt["metadata"]["runtime_settings_hash"] = result["worker_runtime_settings_hash"]
        for level in ("V2", "V3"):
            if level in result.get("levels", {}):
                receipt["levels"][level] = result["levels"][level]
            if receipt["levels"][level]["status"] != "not_run":
                receipt["levels"][level]["evidence_refs"] = ["native/witness/native_receipt.json"]
        if result.get("initial_state"):
            receipt["initial_state_digest"] = canonical_hash(result["initial_state"])
        complete = (result.get("task_success") is True and result.get("status") == "valid"
                    and result.get("worker_versions") == expected_versions and result.get("worker_runtime_settings_hash")
                    and type(result.get("native_initializations")) is int
                    and 1 <= result["native_initializations"] <= 2)
        if complete:
            counts["actual_initializations"] = None
            cold = run_native_attempt(scene, output / "cold_initialization", mode="initialization",
                timeout_s=max(0., deadline - time.monotonic()), expected_versions=expected_versions,
                expected_runtime_settings=result["worker_runtime_settings_hash"], effective_budget=effective_budget,
                budget_hash=budget_hash, work_order=work_order, episode_context=episode_context,
                journal_codec=journal_codec, sorting_history=sorting_history)
            first_count, cold_count = result.get("native_initializations"), cold.get("native_initializations")
            counts["actual_initializations"] = (first_count + cold_count
                if type(first_count) is int and type(cold_count) is int else None)
            drift, errors = {}, []
            if task == "tote_exchange":
                _compare(result["initial_state"], cold.get("initial_state"), "world_fact", drift, errors)
            else:
                from ..sorting_replay import compare_sorting_initial_state
                comparison = compare_sorting_initial_state(result["initial_state"], cold.get("initial_state"))
                errors.extend(comparison["differences"])
                drift.update(comparison["max_errors"])
                write_new_json(output / "sorting_initialization_comparison.json", comparison)
            passed = (cold.get("status") == "valid" and not errors and cold.get("worker_versions") == expected_versions
                and cold.get("worker_runtime_settings_hash") == result["worker_runtime_settings_hash"]
                and type(cold_count) is int and cold_count == 1 and counts["actual_initializations"] <= 3)
            comparison = {"status": "passed" if passed else "failed", "max_abs": drift, "errors": errors,
                          "comparison_tier": "T1_state_tolerance", "process_mode": "independent_process"}
            write_new_json(output / "cold_comparison.json", comparison)
            receipt["cold_start"] = {key: comparison[key] for key in ("status", "comparison_tier", "process_mode")}
            receipt["cold_start"]["evidence_ref"] = "native/cold_comparison.json"
            receipt["witness"] = result.get("witness")
            if passed:
                receipt["levels"]["V1"]["status"] = "passed"
                receipt["levels"]["V1"]["checks"].append("complete native task witnessed required manipulations")
                receipt.update(status="passed", failure_class=None)
    except TimeoutError as exc:
        receipt.update(status="failed", failure_class="budget_exhausted")
        receipt["metadata"]["native_error"] = str(exc)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        receipt.update(status="failed", failure_class="dependency_error")
        receipt["metadata"]["native_error"] = str(exc)
    receipt["timings"]["native_qualification_wall_s"] = time.monotonic() - started
    return _bind_native_evidence(receipt, output)
