"""Standard procedural EAL entry points; legacy commands retain their meaning."""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
COMMANDS = {"run", "sorting-run", "scene-build", "scene-qualify", "scene-validate", "scene-replay", "scene-branch"}


def add_parsers(sub):
    for name in ("run", "sorting-run", "scene-build"):
        parser = sub.add_parser(name, help=("Generate V0/V1 candidates only; not task success" if name == "scene-build"
            else "Initialize a qualified scene; execute only explicit actions/policy/reference"))
        parser.add_argument("--task", choices=("logistics_sorting", "tote_exchange"),
                            default="logistics_sorting" if name == "sorting-run" else None,
                            required=name != "sorting-run")
        parser.add_argument("--robot")
        parser.add_argument("--scene-mode", choices=("procedural", "static"))
        parser.add_argument("--scene", type=Path)
        parser.add_argument("--scene-manifest", type=Path)
        parser.add_argument("--randomization-profile", choices=("clean", "randomized", "stress", "fixture_sku_cpu_dev"))
        parser.add_argument("--qualification", choices=("certified", "diagnostic"),
                            default="diagnostic" if name == "scene-build" else "certified")
        parser.add_argument("--qualification-cache", type=Path, help="Verified certified receipt for this exact fixed manifest")
        parser.add_argument("--seed", type=int)
        parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
        parser.add_argument("--source-root", type=Path, help="Read-only template assets; procedural mode only")
        parser.add_argument("--max-candidates", type=int, default=32)
        parser.add_argument("--wall-timeout", type=float, default=7200.)
        execution = parser.add_mutually_exclusive_group()
        execution.add_argument("--actions", type=Path)
        execution.add_argument("--policy", help="module:function receiving the selected agent profile")
        execution.add_argument("--cap-program", type=Path, help="Offline CaP Python program defining run(api)")
        execution.add_argument("--cap-generate", action="store_true", help="Generate offline CaP from live world facts, then execute native primitives")
        parser.add_argument("--agent-profile", choices=("offline_data_engine", "online_runtime", "aspire_reference"), default="offline_data_engine")
        parser.add_argument("--cap-model", default="gpt-6.1-sol")
        parser.add_argument("--cap-effort", default="medium")
        parser.add_argument("--cap-generation-timeout", type=float, default=600.)
        execution.add_argument("--reference", action="store_true", help="Engineering witness; never policy metrics")
        parser.add_argument("--max-actions", type=int, default=30000)
        parser.add_argument("--output", type=Path, required=True)
    parser = sub.add_parser("scene-qualify", help="V2/V3 native qualification of a fixed manifest; not policy scoring")
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--qualification", choices=("certified", "diagnostic"), default="certified")
    parser.add_argument("--wall-timeout", type=float, default=7200.)
    parser.add_argument("--qualification-cache", type=Path, help="Verify and copy a complete certified receipt and evidence")
    parser.add_argument("--output", type=Path, required=True)
    parser = sub.add_parser("scene-branch", help="Reconstruct and verify a failed prefix before an explicit mechanical suffix")
    parser.add_argument("--wall-timeout", type=float, default=7200.)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--source-attempt", type=Path, required=True)
    parser.add_argument("--checkpoint-action-index", type=int, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser = sub.add_parser("scene-validate", help="Independently validate composed USD and dependency hashes")
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser = sub.add_parser("scene-replay", help="New-process native replay from an immutable source; never resamples")
    parser.add_argument("--wall-timeout", type=float, default=7200.)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--source-attempt", type=Path, required=True)
    parser.add_argument("--checkpoint-action-index", type=int)
    parser.add_argument("--output", type=Path, required=True)


def _check_modes(args):
    if args.randomization_profile == "fixture_sku_cpu_dev" and (args.task != "tote_exchange" or args.split != "dev"):
        raise ValueError("fixture_sku_cpu_dev is supported only for tote_exchange/dev")
    if args.command == "scene-build" and (args.actions or args.policy or args.reference or args.cap_program or args.cap_generate):
        raise ValueError("scene-build produces environment candidates and cannot execute a policy")
    if (getattr(args, "cap_program", None) or getattr(args, "cap_generate", False)) and args.agent_profile != "offline_data_engine":
        raise ValueError("native CaP programs require the offline_data_engine information contract")
    if getattr(args, "qualification_cache", None) and (not args.scene_manifest or args.qualification != "certified"):
        raise ValueError("qualification cache requires certified fixed-manifest mode")
    if args.scene_manifest:
        if args.scene_mode is not None or args.scene or args.seed is not None or args.randomization_profile or args.source_root:
            raise ValueError("manifest mode cannot receive a scene mode, template, seed or randomization override")
        return "manifest"
    mode = args.scene_mode or "procedural"
    if mode == "static":
        if not args.scene or args.seed is not None or args.randomization_profile or args.source_root:
            raise ValueError("static mode requires --scene and forbids randomization overrides")
    elif args.scene:
        raise ValueError("--scene requires --scene-mode static")
    return mode


def dispatch(args):
    """Bound the entire CLI request, including import, hashing and evidence seal."""
    if args.command in {"run", "sorting-run", "scene-build"}:
        _check_modes(args)
    if getattr(args, "_scene_worker", False):
        return execute(args)
    timeout = float(getattr(args, "wall_timeout", 7200.))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("wall timeout must be positive and finite")
    try:
        import pxr  # noqa: F401
        executable = Path(sys.executable)
    except ImportError:
        executable = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
        if not executable.is_file():
            raise ValueError("OpenUSD unavailable; set HOMEBODY_ISAAC_PYTHON to the installed SDK")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    encoded = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    encoded["_scene_worker"] = True
    output = Path(args.output) if getattr(args, "output", None) and args.command != "scene-validate" else None
    publish = output is not None and not output.exists()
    started, expired = time.monotonic(), False
    process = subprocess.Popen([str(executable), str(ROOT / "tools/run_eal_scene.py"),
        "--request-json", json.dumps(encoded)], env=env, start_new_session=True)
    try:
        code = process.wait(timeout=max(.001, timeout - min(1., timeout*.1)))
    except subprocess.TimeoutExpired:
        expired = True
        _stop_request_tree(process, min(.5, timeout*.05))
        code = 124
    except BaseException:
        _stop_request_tree(process, .5)
        raise
    if publish:
        from .generator import write_new_json
        write_new_json(output / "request_supervision.json", {"scope": "entire_CLI_request",
            "exit_code": code, "timed_out": expired, "wall_seconds": time.monotonic()-started,
            "wall_budget_seconds": timeout, "owned_pid": process.pid,
            "coverage": "static_import_compile_validate_render_native_policy_hashing_seal"})
    if expired:
        print(json.dumps({"status": "failed", "failure_class": "budget_exhausted",
                          "reason": "whole request wall deadline", "policy_score_valid": False}))
    return code


def _stop_request_tree(process, grace):
    """Stop only this request's descendants, including their isolated sessions.

    PID handles prevent number reuse from targeting an unrelated process.
    """
    relations = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            relations[int(stat.parent.name)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
    owned = {process.pid}
    while True:
        expanded = owned | {pid for pid, parent in relations.items() if parent in owned}
        if expanded == owned:
            break
        owned = expanded
    handles = []
    for pid in sorted(owned):
        try:
            handles.append(_pidfd_open(pid))
        except ProcessLookupError:
            pass
    try:
        for descriptor in handles:
            try:
                _pidfd_signal(descriptor, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=max(.001, grace))
        except subprocess.TimeoutExpired:
            pass
        for descriptor in handles:
            try:
                _pidfd_signal(descriptor, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=1.)
    finally:
        for descriptor in handles:
            os.close(descriptor)


def _pidfd_open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _libc_pidfd("pidfd_open", pid, 0)


def _pidfd_signal(descriptor, sig):
    if hasattr(signal, "pidfd_send_signal"):
        return signal.pidfd_send_signal(descriptor, sig)
    return _libc_pidfd("pidfd_send_signal", descriptor, sig, None, 0)


def _libc_pidfd(name, *args):
    # Some installed Python builds omit these Linux bindings even though the
    # host glibc exposes them. Keep process-handle safety on both SDK and CLI.
    import ctypes
    library = ctypes.CDLL(None, use_errno=True)
    result = getattr(library, name)(*args)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def execute(args):
    from .generator import build_request, load_scene, qualify_scene, write_new_json
    from .native import native_qualifier, run_native_attempt, source_versions
    from .validation import validate_scene

    if args.command == "scene-validate":
        result = validate_scene(args.scene_manifest)
        if args.output:
            write_new_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["valid"] else 1
    if args.command == "scene-qualify":
        cache = getattr(args, "qualification_cache", None)
        if cache and args.qualification != "certified":
            raise ValueError("qualification cache requires certified mode")
        versions = source_versions(load_scene(args.scene_manifest)["task"]["id"], args.scene_manifest) if cache else None
        result = qualify_scene(args.scene_manifest, args.output, qualification=args.qualification,
            native_qualifier=native_qualifier, timeout_s=args.wall_timeout,
            cache_receipt=cache, versions=versions)
    elif args.command in {"scene-replay", "scene-branch"}:
        result = run_native_attempt(args.scene_manifest, args.output, source=args.source_attempt,
            checkpoint=args.checkpoint_action_index, actions=getattr(args, "actions", None),
            mode="branch" if args.command == "scene-branch" else "replay", timeout_s=args.wall_timeout)
    else:
        mode = _check_modes(args)
        output = Path(args.output)
        # Offline trajectory generation may evaluate an existing scene before
        # a full reference witness succeeds. Hash/V0/V1 loading and native
        # startup/physics checks remain mandatory; V2/V3 certification does
        # not become a prerequisite for recording a valid failed trajectory.
        if mode == "manifest" and (args.cap_program or args.cap_generate):
            manifest = load_scene(args.scene_manifest)
            if manifest["task"]["id"] != args.task:
                raise ValueError("scene manifest task differs from requested task")
            if args.robot and manifest["embodiment"]["id"] != args.robot:
                raise ValueError("scene manifest robot differs from requested robot")
            scene = Path(args.scene_manifest).resolve()
            if scene.is_dir():
                scene /= "scene_manifest.json"
            result = run_native_attempt(scene, output, timeout_s=args.wall_timeout,
                agent_profile=args.agent_profile, cap_program=args.cap_program,
                cap_generate=args.cap_generate, cap_model=args.cap_model,
                cap_effort=args.cap_effort, cap_generation_timeout_s=args.cap_generation_timeout,
                qualification_receipt=getattr(args, "qualification_cache", None))
            print(json.dumps(result, ensure_ascii=False))
            return 0 if result["status"] == "valid" else 1
        if mode == "static":
            from .static import import_static_scene
            output.mkdir(parents=True, exist_ok=False)
            imported = output / "static_scene"
            import_static_scene(args.scene, imported, task=args.task, robot=args.robot, split=args.split,
                                relocate_assets=True)
            scene = imported / "scene_manifest.json"
            result = qualify_scene(scene, output / "qualification", qualification=args.qualification,
                native_qualifier=native_qualifier, timeout_s=args.wall_timeout)
            qualification_path = output / "qualification" / "qualification.json"
        elif mode == "manifest":
            manifest = load_scene(args.scene_manifest)
            if manifest["task"]["id"] != args.task:
                raise ValueError("scene manifest task differs from requested task")
            if args.robot and manifest["embodiment"]["id"] != args.robot:
                raise ValueError("scene manifest robot differs from requested robot")
            scene = Path(args.scene_manifest).resolve()
            if scene.is_dir():
                scene /= "scene_manifest.json"
            cache = getattr(args, "qualification_cache", None)
            versions = source_versions(args.task, scene) if cache else None
            result = qualify_scene(scene, output, qualification=args.qualification,
                native_qualifier=native_qualifier, timeout_s=args.wall_timeout,
                cache_receipt=cache, versions=versions)
            qualification_path = output / "qualification.json"
        else:
            result = build_request(output=output, task=args.task, robot=args.robot, seed=args.seed,
                profile=args.randomization_profile or "randomized", split=args.split,
                qualification=args.qualification, source_root=args.source_root,
                budget={"static_candidates": args.max_candidates, "wall_seconds": args.wall_timeout},
                native_qualifier=native_qualifier)
            scene = output / result["accepted"]["scene_manifest"] if result.get("accepted") else None
            qualification_path = output / result["accepted"]["qualification"] if result.get("accepted") else None
        if result["status"] in {"accepted", "passed"} and (args.actions or args.policy or args.reference or args.cap_program or args.cap_generate):
            if args.qualification != "certified" and not args.reference:
                raise ValueError("policy execution requires certified qualification; diagnostic cannot score a policy")
            result = run_native_attempt(scene, output / "episodes" / "attempt_000",
                actions=args.actions, policy=args.policy, reference=args.reference, max_actions=args.max_actions,
                qualification_receipt=qualification_path if args.qualification == "certified" else None,
                timeout_s=args.wall_timeout, agent_profile=args.agent_profile,
                cap_program=args.cap_program, cap_generate=args.cap_generate, cap_model=args.cap_model,
                cap_effort=args.cap_effort, cap_generation_timeout_s=args.cap_generation_timeout)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in {"accepted", "passed", "pass", "valid"} else 1
