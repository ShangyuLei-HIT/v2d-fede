#!/usr/bin/env python3
"""Detach one existing frozen native preflight, without replay or auto-restart.

The supervisor owns only this preflight. Its intent, identities, heartbeat and
exit record survive loss of the interactive client; success still requires the
preflight's complete native seals and semantic acceptance checks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from tools.fede.handoff_workflow_timing import reference, snapshot, write_once


def read(path):
    return json.loads(Path(path).read_text())


WORKFLOW_ACCEPTANCE_SCOPE = {
    'task': 'logistics_sorting',
    'robot': 'pal_tiago_dual',
    'scene_id': 'logistics_sorting_s01',
}


def validate_workflow_selection(*, task, robot, scene_id):
    """Bind this acceptance to the selected original TIAGO s01 work order."""
    selection = {'task': task, 'robot': robot, 'scene_id': scene_id}
    if selection != WORKFLOW_ACCEPTANCE_SCOPE:
        raise ValueError('workflow acceptance requires TIAGO Sorting s01 '
                         '(logistics_sorting/pal_tiago_dual/logistics_sorting_s01)')
    return selection


def temporary(path):
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT / "runs/test").resolve()):
        raise ValueError("native preflight outputs must stay under runs/test")
    if path.exists():
        raise FileExistsError("existing diagnostic intent/output must never be replayed")
    return path


def wait_for_planning_service(tree, *, timeout_s=90., run=None, clock=None, sleep=None):
    """Readiness only; compare the service with this frozen client's identity."""
    run, clock, sleep = run or subprocess.run, clock or time.monotonic, sleep or time.sleep
    code = """import json,sys,requests
from fede.eal.logistics_motion import freeze_provider_contract
try:
    print(json.dumps({'status':'ready','contract':freeze_provider_contract()}))
except requests.RequestException as exc:
    print(json.dumps({'status':'not_ready','error_type':type(exc).__name__,'reason':str(exc)}))
    sys.exit(2)
except (ValueError,KeyError,TypeError) as exc:
    print(json.dumps({'status':'contract_mismatch','error_type':type(exc).__name__,'reason':str(exc)}))
    sys.exit(3)
"""
    tree = Path(tree).resolve()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree / 'src'), str(tree)]))
    started, attempts, last = clock(), 0, None
    while clock() - started < timeout_s:
        attempts += 1
        try:
            result = run([str(tree / '.venv/bin/python'), '-c', code], cwd=tree, env=env,
                stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
                timeout=min(15., max(.01, timeout_s - (clock() - started))))
        except subprocess.TimeoutExpired:
            last = {'status':'not_ready','error_type':'readiness_process_timeout'}
        else:
            try:
                last = json.loads(result.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError) as exc:
                raise RuntimeError('frozen planning readiness checker failed: ' + result.stderr[-2000:]) from exc
            if result.returncode == 0 and last.get('status') == 'ready':
                return {**last, 'attempts':attempts, 'wall_seconds':clock()-started,
                        'functional_acceptance_claimed':False}
            if result.returncode != 2 or last.get('status') != 'not_ready':
                raise ValueError('frozen planning service contract mismatch: ' + str(last))
        sleep(min(1., max(0., timeout_s - (clock() - started))))
    raise TimeoutError('planning service did not become ready; no native launch attempted: ' + str(last))


def prepare(*, campaign, output, supervision, task=None, robot=None, program=None,
            scene_id=None, workflow=False):
    if workflow:
        if program is not None:
            raise ValueError('workflow diagnostic uses its declared source; a program override is not permitted')
        selection = validate_workflow_selection(
            task=task or WORKFLOW_ACCEPTANCE_SCOPE['task'],
            robot=robot or WORKFLOW_ACCEPTANCE_SCOPE['robot'],
            scene_id=scene_id or WORKFLOW_ACCEPTANCE_SCOPE['scene_id'])
    campaign = Path(campaign).resolve()
    manifest = read(campaign / "execution_tree.json")
    tree = Path(manifest["tree"]).resolve()
    for name, expected in manifest["copied_files"].items():
        if reference(tree / name)["sha256"] != expected:
            raise ValueError("frozen diagnostic implementation changed: " + name)
    output, supervision = temporary(output), temporary(supervision)
    if output == supervision or output.is_relative_to(supervision) or supervision.is_relative_to(output):
        raise ValueError("preflight and supervision need distinct sibling output directories")
    driver = tree / "tools/fede" / ("preflight_functional_workflow.py" if workflow else
                                    "preflight_functional_alignment.py")
    command = [str(tree / ".venv/bin/python"), str(driver), "--campaign", str(campaign),
               "--output", str(output), "--execute"]
    bindings = {"execution_manifest": reference(campaign / "execution_tree.json"),
                "driver": reference(driver)}
    if workflow:
        bindings['source_plan'] = reference(campaign / 'source_plan.json')
        command += ['--task', selection['task'], '--robot', selection['robot'],
                    '--scene-id', selection['scene_id']]
    else:
        if not task or not robot or not program:
            raise ValueError("tool preflight requires task, robot and program")
        bindings["program"] = reference(program)
        command += ["--task", task, "--robot", robot, "--program", bindings["program"]["path"]]
        if scene_id:
            command += ["--scene-id", scene_id]
    supervision.mkdir(parents=True)
    configuration = read(campaign / 'execution_source_config.json')
    if configuration.get('logistics_planning', {}).get('required') is True:
        # A restarted provider may still be importing CUDA libraries. Wait
        # before the physical dispatch intent, with the selected frozen client.
        write_once(supervision / 'planning_readiness.json', wait_for_planning_service(tree))
    intent = {"schema": "fede.functional_diagnostic.supervision.v1", "command": command,
              "cwd": str(tree), "output": str(output), "bindings": bindings,
              "created_unix": time.time(), "automatic_replay": False,
              "contributes_to_campaign_success": False, "workflow": workflow}
    if workflow:
        intent['workflow_selection'] = selection
    write_once(supervision / "intent.json", intent)
    return supervision


def atomic_status(directory, value):
    temporary_path = directory / "status.json.tmp"
    with temporary_path.open("w") as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write("\n")
    os.replace(temporary_path, directory / "status.json")


def stop_owned(child):
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=30)
    except ProcessLookupError:
        child.wait()
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def supervise(directory):
    directory = Path(directory).resolve()
    intent = read(directory / "intent.json")
    if intent.get('workflow'):
        validate_workflow_selection(**intent['workflow_selection'])
    # Consume the launch once, even when a previous outcome is unknown.
    write_once(directory / "supervisor.json", {"identity": snapshot(os.getpid())["identity"],
               "started_unix": time.time()})
    for binding in intent["bindings"].values():
        if reference(binding["path"]) != binding:
            raise ValueError("diagnostic input changed after launch intent")
    if Path(intent["output"]).exists():
        raise FileExistsError("native root already exists; reconcile it without replay")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(intent["cwd"]) / "src"), intent["cwd"]]),
               PYTHONUNBUFFERED="1")
    stopping = []

    def stopped(number, _frame):
        stopping.append(number)

    original_handlers = {}
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        original_handlers[number] = signal.getsignal(number)
        signal.signal(number, stopped)
    started = time.monotonic()
    child = None
    try:
        with (directory / "preflight.log").open("xb") as log:
            child = subprocess.Popen(intent["command"], cwd=intent["cwd"], env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            identity = snapshot(child.pid)["identity"]
            write_once(directory / "child.json", {"identity": identity, "started_unix": time.time()})
            while child.poll() is None:
                atomic_status(directory, {"status": "stopping" if stopping else "running",
                    "child": identity, "updated_unix": time.time(),
                    "wall_seconds": time.monotonic() - started, "automatic_replay": False})
                if stopping:
                    # This process group was created by this supervisor. Never
                    # match or signal unrelated native workers by their names.
                    stop_owned(child)
                    break
                time.sleep(1)
        summary_path = Path(intent["output"]) / "summary.json"
        closed = child.returncode == 0 and summary_path.is_file() and not stopping
        result = {"status": "driver_closed" if closed else "requires_review",
            "exit_code": child.returncode, "signals": stopping, "updated_unix": time.time(),
            "wall_seconds": time.monotonic() - started, "automatic_replay": False,
            "functional_acceptance_passed": False,
            "summary": reference(summary_path) if summary_path.is_file() else None}
        write_once(directory / "exit.json", result)
        atomic_status(directory, result)
        return 0 if closed else 1
    except BaseException as exc:
        stop_owned(child)
        if isinstance(exc, OSError) and exc.errno == 122:
            raise
        result = {"status": "requires_review", "error_type": type(exc).__name__, "reason": str(exc),
                  "updated_unix": time.time(), "automatic_replay": False,
                  "child": snapshot(child.pid) if child else None}
        write_once(directory / "supervisor_failure.json", result)
        atomic_status(directory, result)
        raise
    finally:
        for number, handler in original_handlers.items():
            signal.signal(number, handler)


def launch(directory):
    directory = Path(directory).resolve()
    intent = read(directory / "intent.json")
    script = Path(intent["cwd"]) / "tools/fede/start_functional_diagnostic.py"
    command = [sys.executable, str(script), "--supervise", str(directory)]
    write_once(directory / "launch_intent.json", {"command": command, "unix": time.time(),
                   "supervisor_source": reference(script), "automatic_replay": False})
    with (directory / "supervisor.log").open("xb") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    identity = snapshot(child.pid)["identity"]
    write_once(directory / "launched.json", {"identity": identity, "unix": time.time()})
    return {"supervision": str(directory), "identity": identity, "automatic_replay": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervise", type=Path)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--supervision", type=Path)
    parser.add_argument("--task", choices=("logistics_sorting", "tote_exchange"))
    parser.add_argument("--robot", choices=("g1_dex3", "pal_tiago_dual"))
    parser.add_argument("--program", type=Path)
    parser.add_argument("--scene-id")
    parser.add_argument("--workflow", action="store_true")
    args = parser.parse_args(argv)
    if args.supervise:
        return supervise(args.supervise)
    if not args.campaign or not args.output or not args.supervision:
        parser.error("campaign, output and supervision are required")
    directory = prepare(campaign=args.campaign, output=args.output, supervision=args.supervision,
                        task=args.task, robot=args.robot, program=args.program,
                        scene_id=args.scene_id, workflow=args.workflow)
    print(json.dumps(launch(directory)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
