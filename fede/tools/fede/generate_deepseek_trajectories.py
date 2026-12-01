#!/usr/bin/env python3
"""Generate replay-validated RoboTwin trajectories with an OpenAI-compatible VLM.

The script is intentionally small and resumable.  It starts a real RoboTwin
worker, asks DeepSeek for one gated FEDE program per task, executes the program,
then rebuilds the episode in a fresh worker and accepts the trajectory only when
both the terminal digest and frozen verdict agree.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from fede.cap_generation.generator import CandidateGenerator
from fede.cap_generation.prompts import PromptBuilder
from fede.eal.backends.robotwin import RoboTwinWorkerClient
from fede.providers.base import ProviderError, scrub_secrets
from fede.providers.openai_compatible import OpenAICompatibleProvider
from fede.workers import WorkerProcess, WorkerSpec

DEFAULT_TASKS = (
    "stack_blocks_two",
    "stack_blocks_three",
    "place_empty_cup",
    "handover_block",
    "place_shoe",
)
DEFAULT_SEEDS = {
    "stack_blocks_two": 1,
    "stack_blocks_three": 0,
    "place_empty_cup": 0,
    "handover_block": 0,
    "place_shoe": 0,
}
BASE_SELF_ATTRS = {
    "mem", "rng", "grasp_actor", "place_actor", "move_by_displacement",
    "move_to_pose", "open_gripper", "close_gripper", "back_to_origin", "move",
    "try_move", "delay", "get_arm_pose", "gripper_opening", "held_actor", "mark",
}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _sha(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _wait_socket(path: Path, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.2)
    raise TimeoutError(f"worker socket did not appear: {path}")


def _instruction(root: Path, task: str) -> str:
    path = root / "description" / "task_instruction" / f"{task}.json"
    if not path.is_file():
        return task
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return task
    return str(data.get("full_description", task))


def _task_hint(task: str) -> str:
    hints = {
        "stack_blocks_two": (
            "Use block1 then block2. Select arm with block.get_pose().p[0] (<0 left, otherwise right). "
            "For each block use self.move(self.grasp_actor(block, arm_tag=arm, pre_grasp_dis=0.09)); "
            "when a block uses a different arm from the previous block, first set "
            "other_arm = ArmTag('right') if arm == ArmTag('left') else ArmTag('left'), then "
            "the grasp call must be exactly self.move(self.grasp_actor(block, arm_tag=arm, "
            "pre_grasp_dis=0.09), self.back_to_origin(arm_tag=other_arm)); "
            "otherwise call self.move with grasp_actor alone. "
            "self.move(self.move_by_displacement(arm_tag=arm, z=0.07)), then "
            "self.move(self.place_actor(block, target_pose=target, arm_tag=arm, "
            "functional_point_id=0, pre_dis=0.05, dis=0.0, pre_dis_axis='fp')) and a final lift. "
            "Put block1 at self.block1_target_pose; put block2 on "
            "block1.get_functional_point(1, 'list'). Use self.mem for the previous actor."
        ),
        "stack_blocks_three": (
            "Use block1, block2, block3 in that order and the same grasp/lift/place pattern; "
            "when switching arms, set other_arm = ArmTag('right') if arm == ArmTag('left') "
            "else ArmTag('left'), then combine the new grasp with "
            "self.back_to_origin(arm_tag=other_arm) in one self.move call, exactly as "
            "self.move(self.grasp_actor(block, arm_tag=arm, pre_grasp_dis=0.09), "
            "self.back_to_origin(arm_tag=other_arm)). "
            "self.move(self.grasp_actor(...)), self.move(self.move_by_displacement(...)), "
            "self.move(self.place_actor(..., functional_point_id=0, pre_dis=0.05, dis=0.0, "
            "pre_dis_axis='fp')), then lift. Put block1 at self.block1_target_pose; "
            "put each later block on the previous block functional point 1 as a list, "
            "and always use pre_dis_axis='fp' for every stacking placement. "
            "Select each arm from block.get_pose().p[0]."
        ),
        "place_empty_cup": (
            "Use cup and coaster. Arm selection is exact: if cup.get_pose().p[0] > 0 use "
            "ArmTag('right'), otherwise use ArmTag('left'). The canonical sequence is "
            "self.move(self.close_gripper(arm_tag=arm, pos=0.6)), then "
            "self.move(self.grasp_actor(cup, arm_tag=arm, pre_grasp_dis=0.1, "
            "contact_point_id=2 if left else 0)), then "
            "self.move(self.move_by_displacement(arm_tag=arm, z=0.08, move_axis='arm')). "
            "Set target=coaster.get_functional_point(0, 'list') and call "
            "self.move(self.place_actor(cup, arm_tag=arm, target_pose=target, "
            "functional_point_id=0, pre_dis=0.05)), then lift with "
            "self.move(self.move_by_displacement(arm_tag=arm, z=0.05, move_axis='arm')) "
            "after releasing. Do not use move_to_pose."
        ),
        "handover_block": (
            "Use box, target_box, and self.block_middle_pose. Set original_arm to "
            "ArmTag('left') when box.get_pose().p[0] < 0, otherwise ArmTag('right'); set "
            "other_arm to the explicit opposite ArmTag. "
            "The canonical left grasp is self.move(self.grasp_actor(box, arm_tag=left, "
            "pre_grasp_dis=0.07, grasp_dis=0.0, contact_point_id=[0,1,2,3])) followed by "
            "self.move(self.move_by_displacement(arm_tag=left, z=0.1)). Keep the box held while "
            "placing at self.block_middle_pose with "
            "self.move(self.place_actor(box, target_pose=self.block_middle_pose, arm_tag=left, "
            "functional_point_id=0, pre_dis=0, dis=0, is_open=False, constrain='free')). "
            "Then grasp with the opposite arm using contact_point_id=[4,5,6,7], open the original "
            "gripper, and lift the original arm. Finish with one self.move containing both "
            "self.back_to_origin(original_arm) and "
            "self.place_actor(box, target_pose=target_box.get_functional_point(1, 'list'), "
            "arm_tag=other_arm, functional_point_id=0, pre_dis=0.05, dis=0.0, "
            "constrain='align', pre_dis_axis='fp')."
        ),
        "place_shoe": (
            "Use shoe and target_block. Set arm to ArmTag('left') when shoe.get_pose().p[0] < 0, "
            "otherwise ArmTag('right'). Use the exact "
            "sequence self.move(self.grasp_actor(shoe, arm_tag=arm, pre_grasp_dis=0.1, "
            "gripper_pos=0)), self.move(self.move_by_displacement(arm_tag=arm, z=0.07)), then "
            "target=target_block.get_functional_point(0, 'list') and "
            "self.move(self.place_actor(shoe, arm_tag=arm, target_pose=target, "
            "functional_point_id=0, pre_dis=0.12, constrain='align')), followed by "
            "self.move(self.open_gripper(arm_tag=arm))."
        ),
    }
    return hints.get(task, "Use only the actors and anchors listed below.")


def _prompt(task: str, instruction: str, actors: list[str], anchors: dict[str, Any]) -> str:
    actor_text = ", ".join(actors) or "none"
    anchor_text = json.dumps(anchors, ensure_ascii=False, sort_keys=True)
    contract = """You write one executable FEDE RoboTwin program for a real SAPIEN worker.
Return exactly one Python code block and no explanation.
The program must assign a literal PROGRAM dictionary with schema 'fede.program.v1' and define
ordered block_01_... functions, each accepting only self. Use only the injected self facade,
ArmTag, math, np, PlanningError, and the builtins supplied by the worker.
Every action tuple returned by a facade action must be passed to self.move(...).
Use actor.get_pose().p for arm selection and actor.get_functional_point(index, 'list') for target poses.
Use self.mem for state between blocks. Never use imports, files, time, random, private names,
underlying task objects, direct physics, or any completion/grader query. Keep the program under
20,000 characters and use no underscore-prefixed variable names.
Use the exact facade keyword names: grasp_actor(actor, arm_tag=..., pre_grasp_dis=...),
grasp_dis=..., gripper_pos=..., contact_point_id=...), close_gripper(arm_tag=..., pos=...),
move_by_displacement(arm_tag=..., z=..., move_axis=...), place_actor(actor, target_pose=...,
arm_tag=..., functional_point_id=..., pre_dis=..., dis=..., pre_dis_axis=...,
is_open=..., constrain=...), open_gripper(arm_tag=...), and back_to_origin(arm_tag=...).
Do not invent aliases such as target=, pose=, functional_point=, post_dis=, or unknown
keyword arguments. Do not use move_to_pose; use place_actor for object placement.
ArmTag has no opposite attribute; construct the other arm explicitly with
ArmTag('right') if arm == ArmTag('left') else ArmTag('left').
The only valid movement form is, for example,
`self.move(self.grasp_actor(actor, arm_tag=arm, pre_grasp_dis=0.08))`,
`self.move(self.move_by_displacement(arm_tag=arm, z=0.08))`, or
`self.move(self.open_gripper(arm_tag=arm))`. Never pass a literal tuple, string,
or separate arm/action arguments to `self.move`; never call a movement facade
without wrapping its returned action in `self.move(...)`.
"""
    builder = PromptBuilder(mode="instruction")
    builder.add("contract", contract)
    builder.add("task", f"Task instruction: {instruction}\nTask name: {task}")
    builder.add("scene", f"Available actor attributes: {actor_text}\nPublic target anchors: {anchor_text}")
    builder.add("hint", _task_hint(task))
    return builder.build()


def _self_attrs(actors: list[str], anchors: dict[str, Any]) -> frozenset[str]:
    return frozenset(BASE_SELF_ATTRS | set(actors) | set(anchors))


def _start_spec(task: str, seed: int, task_config: str) -> dict[str, Any]:
    return {
        "task": task,
        "seed": int(seed),
        "task_config": task_config,
        "embodiment": ["aloha-agilex"],
        "load_simulator": True,
        "grader_version": "rtg-1",
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    """Read one evidence JSON object, returning ``None`` for malformed files."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _same_int(value: Any, expected: int) -> bool:
    try:
        return int(value) == int(expected)
    except (TypeError, ValueError):
        return False


def _resume_artifacts_valid(
    task_dir: Path,
    manifest: dict[str, Any],
    *,
    task: str,
    seed: int,
    model: str,
) -> bool:
    """Validate all immutable evidence before skipping a task on ``--resume``.

    A task manifest is an index, not proof by itself.  The checks intentionally
    derive paths from the task directory and candidate name, so a stale or
    path-traversing ``attempt_dir`` field cannot make resume trust unrelated
    artifacts.
    """

    try:
        manifest_seed = int(manifest.get("seed", -1))
    except (TypeError, ValueError):
        return False
    if (
        manifest.get("schema") != "fede.deepseek.task.v1"
        or manifest.get("status") != "valid"
        or manifest.get("task") != task
        or manifest_seed != int(seed)
        or manifest.get("model") != model
    ):
        return False
    accepted = manifest.get("accepted")
    if not isinstance(accepted, dict) or accepted.get("status") != "valid":
        return False
    accepted_hdf5 = accepted.get("hdf5")
    if not isinstance(accepted_hdf5, dict) or accepted_hdf5.get("status") != "pass":
        return False
    candidate_name = accepted.get("candidate")
    if not isinstance(candidate_name, str) or not candidate_name.startswith("candidate-"):
        return False
    candidate_dir = task_dir / candidate_name
    try:
        candidate_dir = candidate_dir.resolve()
        task_root = task_dir.resolve()
        candidate_dir.relative_to(task_root)
    except (OSError, ValueError):
        return False
    attempt_dir = candidate_dir / "attempt"
    required_files = (
        candidate_dir / "program.py",
        candidate_dir / "candidate.json",
        candidate_dir / "execution.json",
        candidate_dir / "replay.json",
        attempt_dir / "attempt.json",
        attempt_dir / "stream.npz",
        task_dir / f"{task}.h5",
        task_dir / "export.json",
    )
    try:
        if any(not path.is_file() or path.stat().st_size == 0 for path in required_files):
            return False
    except OSError:
        return False

    candidate = _read_json(candidate_dir / "candidate.json")
    execution = _read_json(candidate_dir / "execution.json")
    replay = _read_json(candidate_dir / "replay.json")
    attempt = _read_json(attempt_dir / "attempt.json")
    export = _read_json(task_dir / "export.json")
    if not all(isinstance(value, dict) for value in (candidate, execution, replay, attempt, export)):
        return False
    assert candidate is not None and execution is not None and replay is not None
    assert attempt is not None and export is not None

    execution_verdict = execution.get("verdict")
    replay_verdict = replay.get("verdict")
    attempt_replay = attempt.get("replay")
    stream_ref = execution.get("stream_ref")
    if not isinstance(stream_ref, str):
        return False
    try:
        stream_path = Path(stream_ref).resolve()
        if stream_path != (attempt_dir / "stream.npz").resolve():
            return False
    except OSError:
        return False
    return (
        candidate.get("prompt_hash") == manifest.get("prompt_hash")
        and execution.get("status") == "valid"
        and isinstance(execution_verdict, dict)
        and execution_verdict.get("hb_strict") == "success"
        and replay.get("status") == "valid"
        and replay.get("digest_match") is True
        and isinstance(replay_verdict, dict)
        and replay_verdict.get("hb_strict") == execution_verdict.get("hb_strict")
        and attempt.get("schema") == "fede.trajectory.attempt.v1"
        and attempt.get("status") == "valid"
        and attempt.get("task") == task
        and _same_int(attempt.get("seed"), seed)
        and attempt.get("model") == model
        and isinstance(attempt_replay, dict)
        and attempt_replay.get("status") == "valid"
        and attempt_replay.get("digest_match") is True
        and attempt_replay.get("verdict_match") is True
        and export.get("status") == "pass"
        and accepted_hdf5.get("returncode") == 0
        and isinstance(accepted_hdf5.get("loader"), dict)
        and int(accepted_hdf5["loader"].get("rows", 0)) > 0
        and accepted.get("candidate") == candidate_name
    )


def _export_hdf5(worker_python: str, attempt_dir: Path, target: Path) -> dict[str, Any]:
    code = (
        "import json; "
        "from fede.export import export_attempt, xpolicylab_dataloader_smoke; "
        f"p=export_attempt({str(attempt_dir)!r}, {str(target)!r}); "
        "print(json.dumps(xpolicylab_dataloader_smoke(p), sort_keys=True))"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
    completed = subprocess.run([worker_python, "-c", code], env=env, capture_output=True, text=True, check=False)
    result: dict[str, Any] = {
        "status": "pending",
        "returncode": completed.returncode,
        "stderr": scrub_secrets(completed.stderr[-2000:]),
    }
    if completed.returncode == 0:
        try:
            loader = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            loader = None
        if isinstance(loader, dict) and int(loader.get("rows", 0)) > 0:
            result.update({"status": "pass", "loader": loader})
        else:
            result["stdout"] = scrub_secrets(completed.stdout[-2000:])
    return result


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    root = Path(args.root).resolve()
    tasks = tuple(args.tasks or DEFAULT_TASKS)
    seeds = {task: int(args.seed.get(task, DEFAULT_SEEDS.get(task, 0))) for task in tasks}
    key = os.environ.get("FEDE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("FEDE_API_KEY or OPENAI_API_KEY is required")
    provider = OpenAICompatibleProvider(endpoint=args.endpoint, api_key=key, timeout_s=args.provider_timeout)
    generator = CandidateGenerator(provider, max_gate_repairs=2)
    socket_path = Path(tempfile.mkdtemp(prefix="fede-deepseek-")) / "worker.sock"
    worker = WorkerProcess(WorkerSpec(root=str(root), python=str(args.python), gpu=0, socket=str(socket_path), log_dir=str(output / "worker_logs"))).start()
    records: list[dict[str, Any]] = []
    llm_calls = 0
    try:
        _wait_socket(socket_path, args.worker_timeout)
        client = await RoboTwinWorkerClient.connect(socket_path, start_timeout_s=args.start_timeout)
        hello = await client.hello()
        _write(output / "hello.json", hello)
        for task in tasks:
            task_dir = output / task
            task_dir.mkdir(parents=True, exist_ok=True)
            existing_manifest = task_dir / "manifest.json"
            if getattr(args, "resume", False) and existing_manifest.is_file():
                existing = _read_json(existing_manifest)
                if existing is not None and _resume_artifacts_valid(
                    task_dir, existing, task=task, seed=seeds[task], model=args.model
                ):
                    records.append(existing)
                    continue
            spec = _start_spec(task, seeds[task], args.task_config)
            setup = await client.start_episode(spec)
            _write(task_dir / "start.json", setup)
            actors = [str(item.get("name")) for item in setup.get("actor_registry", []) if item.get("name")]
            anchors = dict(setup.get("public_anchors") or {})
            await client.close_episode()
            instruction = _instruction(root, task)
            prompt = _prompt(task, instruction, actors, anchors)
            prompt_hash = _sha(prompt)
            attrs = _self_attrs(actors, anchors)
            attempts: list[dict[str, Any]] = []
            accepted = None
            for sample_index in range(args.max_samples_per_task):
                if llm_calls >= args.max_llm_calls:
                    raise RuntimeError("LLM call budget exhausted")
                llm_calls += 1
                candidate = generator.generate(
                    prompt,
                    prompt_hash=prompt_hash,
                    model=args.model,
                    sample_idx=sample_index,
                    temperature=args.temperature,
                    max_output_tokens=args.max_output_tokens,
                    self_attrs=attrs,
                )
                source = scrub_secrets(candidate.source)
                candidate_dir = task_dir / f"candidate-{sample_index + 1:02d}"
                candidate_dir.mkdir(parents=True, exist_ok=True)
                (candidate_dir / "program.py").write_text(source, encoding="utf-8")
                _write(candidate_dir / "candidate.json", {
                    **candidate.as_dict(),
                    "sample_idx": sample_index,
                    "prompt_hash": prompt_hash,
                    "response": {"model_id": getattr(candidate.response, "model_id", ""), "usage": dict(getattr(candidate.response, "usage", {}) or {}), "text_hash": _sha(scrub_secrets(getattr(candidate.response, "text", "")))},
                })
                if not candidate.gate.ok:
                    attempts.append({"candidate": str(candidate_dir.name), "status": "gate_reject", "gate": candidate.gate.as_dict()})
                    continue
                attempt_dir = candidate_dir / "attempt"
                await client.start_episode(spec)
                execution = await client.run_attempt({"attempt_id": f"{task}-deepseek-{sample_index + 1:02d}", "grader_version": "rtg-1", "out_dir": str(attempt_dir), "program": source, "budgets": {"max_ticks": args.max_ticks, "attempt_timeout_s": args.attempt_timeout}})
                _write(candidate_dir / "execution.json", execution)
                valid_success = execution.get("status") == "valid" and execution.get("verdict", {}).get("hb_strict") == "success" and execution.get("stream_ref")
                await client.close_episode()
                replay = None
                if valid_success:
                    await client.start_episode(spec)
                    replay = await client.replay({"attempt_id": f"{task}-deepseek-{sample_index + 1:02d}-replay", "grader_version": "rtg-1", "stream_ref": execution["stream_ref"], "expected_state_digest": execution.get("state_digest")})
                    _write(candidate_dir / "replay.json", replay)
                    replay_ok = replay.get("status") == "valid" and replay.get("digest_match") is True and replay.get("verdict", {}).get("hb_strict") == execution.get("verdict", {}).get("hb_strict")
                else:
                    replay_ok = False
                attempt_record = {"candidate": candidate_dir.name, "execution_status": execution.get("status"), "execution_verdict": execution.get("verdict"), "replay_status": replay.get("status") if replay else None, "replay_digest_match": replay.get("digest_match") if replay else None, "replay_verdict_match": (replay.get("verdict", {}).get("hb_strict") == execution.get("verdict", {}).get("hb_strict")) if replay else None}
                attempts.append(attempt_record)
                if replay_ok:
                    attempt_json = {
                        "schema": "fede.trajectory.attempt.v1",
                        "status": "valid",
                        "attempt_id": execution.get("attempt_id"),
                        "task": task,
                        "instruction": instruction,
                        "seed": seeds[task],
                        "model": args.model,
                        "verdict": execution.get("verdict"),
                        "replay": {"status": replay.get("status"), "digest_match": replay.get("digest_match"), "verdict_match": True},
                        "source": {"candidate": candidate_dir.name, "stream": "stream.npz"},
                    }
                    _write(attempt_dir / "attempt.json", attempt_json)
                    hdf5_path = task_dir / f"{task}.h5"
                    hdf5 = _export_hdf5(args.python, attempt_dir, hdf5_path)
                    _write(task_dir / "export.json", hdf5)
                    try:
                        export_ok = (
                            hdf5.get("status") == "pass"
                            and hdf5_path.is_file()
                            and hdf5_path.stat().st_size > 0
                        )
                    except OSError:
                        export_ok = False
                    attempts[-1]["hdf5"] = hdf5
                    if not export_ok:
                        attempts[-1]["status"] = "export_failed"
                        await client.close_episode()
                        continue
                    await client.close_episode()
                    accepted = {"task": task, "seed": seeds[task], "status": "valid", "candidate": candidate_dir.name, "attempt_dir": str(attempt_dir), "verdict": execution.get("verdict"), "replay": {"status": replay.get("status"), "digest_match": replay.get("digest_match"), "verdict_match": True}, "hdf5": hdf5}
                    break
                await client.close_episode()
            if accepted is None:
                accepted = {"task": task, "seed": seeds[task], "status": "failed", "attempts": attempts}
            record = {"schema": "fede.deepseek.task.v1", "task": task, "seed": seeds[task], "model": args.model, "status": accepted.get("status"), "accepted": accepted, "attempts": attempts, "prompt_hash": prompt_hash, "actors": actors, "anchors": anchors}
            _write(task_dir / "manifest.json", record)
            records.append(record)
            _write(output / "manifest.json", {"schema": "fede.deepseek.trajectory_campaign.v1", "model": args.model, "endpoint": args.endpoint, "tasks": list(tasks), "llm_calls": llm_calls, "records": records})
        await client.close()
    finally:
        provider.close()
        worker.stop()
    return {"schema": "fede.deepseek.trajectory_campaign.v1", "model": args.model, "endpoint": args.endpoint, "llm_calls": llm_calls, "tasks": list(tasks), "records": records}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", action="append", default=[], metavar="TASK=SEED")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--max-samples-per-task", type=int, default=3)
    parser.add_argument("--max-llm-calls", type=int, default=60)
    parser.add_argument("--max-ticks", type=int, default=15000)
    parser.add_argument("--attempt-timeout", type=float, default=600)
    parser.add_argument("--provider-timeout", type=float, default=180)
    parser.add_argument("--worker-timeout", type=float, default=180)
    parser.add_argument("--start-timeout", type=float, default=360)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.seed = {item.split("=", 1)[0]: int(item.split("=", 1)[1]) for item in args.seed}
    os.environ.setdefault("FEDE_CUROBO_DISABLE_CUDA_GRAPH", "1")
    try:
        result = asyncio.run(_run(args))
    except (ProviderError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        result = {
            "schema": "fede.deepseek.trajectory_campaign.v1",
            "status": "error",
            "model": args.model,
            "endpoint": args.endpoint,
            "tasks": list(args.tasks or DEFAULT_TASKS),
            "llm_calls": 0,
            "error": scrub_secrets(f"{type(exc).__name__}: {exc}"),
        }
        _write(Path(args.output) / "manifest.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if all(row.get("status") == "valid" for row in result["records"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
