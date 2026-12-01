"""Blockwise CaP: release workers, replay verified prefixes, then execute one block."""
from __future__ import annotations

import ast
import json
import shutil
import time
from pathlib import Path

from fede_runtime.ids import sha256
from fede_runtime.program import parse_program

from ..recovery.native import bundle_digest, concatenate_path
from ..usage import COST_TOKEN_KEYS, token_cost
from .feedback import build_recovery_feedback


def split_first(source):
    program = parse_program(source)
    names = list(program.block_names)

    def select(selected):
        tree = ast.parse(program.source)
        tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)
                     or node.name not in names or node.name in selected]
        return ast.unparse(tree) + "\n"

    return select(names[:1]), select(names[1:]) if len(names) > 1 else None


async def run_blockwise(executor, cell, output):
    from ..execution import file_hash, write_json

    output = Path(output)
    options = cell.get("options", {})
    if options.get("recovery", cell.get("group") in {"B", "B_prime", "D"}):
        raise ValueError("blockwise is a separate policy ablation; recovery trees require oneshot mode")
    limit = int(executor.config.get("generation", {}).get("max_blockwise_steps", 30))
    if not 1 <= limit <= 100:
        raise ValueError("max_blockwise_steps must be in 1..100")
    spec = executor.episode_spec(cell)
    privilege = spec["program_privilege"]
    start = time.monotonic()
    cost = {**dict.fromkeys(COST_TOKEN_KEYS, 0), "ticks": 0,
            "prefix_replay_ticks": 0, "verification_ticks": 0, "plan_calls": 0, "api_calls": 0}
    generations, steps, segments = [], [], []
    current = options.get("candidate")
    source = options.get("program_source") or (current or {}).get("program")
    if source is None:
        current = await executor.generate(cell, output / "generation-000")
        source = current["program"]
    initial_source = source
    parent = None
    memory = None
    final = None
    execution_seconds = 0.0
    write_json(output / "episode.json", spec)
    (output / "program.py").write_text(initial_source)

    def charge(candidate):
        if candidate:
            generations.append({key: candidate[key] for key in
                ("model_id", "prompt_hash", "code_hash", "cache_hit", "usage", "logical_usage") if key in candidate})
            for key in COST_TOKEN_KEYS:
                cost[key] += token_cost(candidate)[key]

    charge(current)
    for index in range(limit):
        directory = output / "blocks" / f"step-{index:03d}"
        directory.mkdir(parents=True)
        from fede_runtime.native_gate import check_native_program
        gate = check_native_program(source)
        if not gate.ok or (current or {}).get("gate", {}).get("ok") is False:
            final = executor._rejected_candidate(cell, current or {},
                (current or {}).get("gate") or gate.to_dict(), directory,
                f"{cell.get('cell_id', 'cell')}-blockwise", "initial", privilege)
            break
        single, remaining = split_first(source)
        (directory / "program.py").write_text(single)
        budgets = executor.budgets()
        budgets["max_ticks"] -= cost["ticks"]
        budgets["max_plan_calls"] -= cost["api_calls"]
        budgets["attempt_timeout_s"] -= execution_seconds
        if min(budgets["max_ticks"], budgets["max_plan_calls"], budgets["attempt_timeout_s"]) <= 0:
            final = dict(parent or {})
            final.update(failure={"type": "native_action_budget", "recoverable": False})
            break
        before = bundle_digest(Path(parent["stream_ref"]).parent) if parent else None
        prefix_ticks = int(parent.get("ticks", 0)) if parent else 0
        try:
            # A new process at each decision boundary prevents retaining hidden
            # simulator state. Only recorded controls and explicit program memory cross it.
            async with executor.session(directory / "worker_logs") as client:
                started = await client.start_episode(spec)
                if parent:
                    restored = ({"status": "valid", "replayed_ticks": 0,
                        "checkpoint_digest_match": started.get("setup_digest") == parent["state_digest"],
                        "checkpoint_state_digest": started.get("setup_digest")}
                        if prefix_ticks == 0 else await client.replay({"stream_ref": parent["stream_ref"],
                        "checkpoint_tick": prefix_ticks, "stop_at_checkpoint": True,
                        "sustain_checks": spec["sustain_checks"],
                        "expected_checkpoint_digest": parent["state_digest"],
                        "expected_checkpoint_values": parent.get("state_values")}))
                    write_json(directory / "checkpoint.json", restored)
                    cost["prefix_replay_ticks"] += int(restored.get("replayed_ticks", 0))
                    if restored.get("status") != "valid" or not (
                            restored.get("checkpoint_digest_match") is True
                            or restored.get("checkpoint_state_match") is True):
                        raise RuntimeError("blockwise prefix did not match the recorded checkpoint")
                execution_start = time.monotonic()
                execution = await client.run_attempt({"attempt_id": f"blockwise-{index}",
                    "program": single, "out_dir": str(directory / "suffix"), "budgets": budgets,
                    "program_privilege": privilege, "pause_after_program": True,
                    "inherit_prefix_grader": bool(parent and prefix_ticks),
                    "continuation_state": memory, "settle_ticks": 125,
                    "sustain_checks": spec["sustain_checks"]})
                execution_seconds += time.monotonic() - execution_start
                await client.close_episode()
            if parent and bundle_digest(Path(parent["stream_ref"]).parent) != before:
                raise RuntimeError("blockwise continuation changed a parent bundle")
            write_json(directory / "execution.json", execution)
            cost["ticks"] += int(execution.get("ticks", 0))
            cost["plan_calls"] += len(execution.get("performance", {}).get("planner_calls", []))
            cost["api_calls"] += int(execution.get("api_call_count", 0))
            if execution.get("status") != "valid":
                final = execution
                break
            if parent:
                full = directory / "full_stream.npz"
                if int(execution.get("ticks", 0)):
                    total = concatenate_path(parent["stream_ref"], execution["stream_ref"], prefix_ticks, full)
                else:
                    shutil.copy2(parent["stream_ref"], full)
                    total = prefix_ticks
                execution.update(suffix_stream_ref=execution["stream_ref"],
                                 stream_ref=str(full), ticks=total)
            replay = await executor.verify(spec, execution, directory / "verification")
            cost["verification_ticks"] += int(replay.get("ticks", 0))
            final = executor._attempt_record(cell, execution, replay, directory, "initial", privilege)
            final.update(executor.information_access(cell))
            final["blockwise_step"] = index
            write_json(directory / "boundary.json", final)
            steps.append(final)
            segments.append({"kind": "blockwise", "tick0": prefix_ticks,
                             "tick1": execution["ticks"], "attempt_id": execution.get("attempt_id")})
            if final["status"] != "valid" or final.get("success") or execution.get("failure"):
                break
            parent = final
            memory = execution.get("continuation_state")
            if index + 1 >= limit:
                final = dict(parent)
                final.update(failure={"type": "native_action_budget", "recoverable": False},
                             reason="blockwise step budget exhausted")
                break
            feedback = build_recovery_feedback(parent, tiers=("F0", "F2"), agent_profile=spec["agent_profile"])
            feedback["blockwise"] = {
                "completed_blocks": index + 1, "remaining_program": remaining,
                "contract": "Choose PROGRAM.blockwise_decision = 'continue', 'revise', or 'stop'. "
                "continue executes the next block of remaining_program unchanged; revise returns "
                "replacement remaining blocks only; stop ends this episode. All choices must return "
                "a valid program; for stop return a single pass block. self.mem and self.rng survive "
                "worker release. Persist only finite numeric values, containers, poses, arms or actors "
                "in self.mem; no functions/actions. Do not repeat completed blocks."}
            current = await executor.generate({**cell, "sample_idx": int(cell.get("sample_idx", 0)) + index + 1},
                output / f"generation-{index + 1:03d}", feedback=feedback)
            charge(current)
            decision_gate = check_native_program(current["program"])
            if not decision_gate.ok or current.get("gate", {}).get("ok") is False:
                final = dict(parent)
                final.update(success=False, failure={"type": "code_contract", "recoverable": False})
                break
            decision = parse_program(current["program"]).metadata.get("blockwise_decision")
            write_json(directory / "decision.json", {"decision": decision,
                "candidate_sha256": sha256(current),
                "prefix_stream_sha256": file_hash(parent["stream_ref"]),
                "parent_bundle_sha256_before": before,
                "worker_released": True})
            if decision == "stop":
                final = dict(parent)
                final.update(failure={"type": "premature_finish", "recoverable": True})
                break
            if decision == "continue" and remaining:
                source = remaining
            elif decision == "revise":
                source = current["program"]
            else:
                final = dict(parent)
                final.update(failure={"type": "code_contract", "recoverable": False},
                             reason="invalid blockwise decision or no remaining block to continue")
                break
        except Exception as exc:  # noqa: BLE001 - retain every immutable boundary on interruption
            final = {"status": "infra_error", "reason": f"{type(exc).__name__}: {exc}"}
            write_json(directory / "error.json", final)
            break
    else:
        final = dict(parent or {})
        final.update(failure={"type": "native_action_budget", "recoverable": False},
                     reason="blockwise step budget exhausted")
    final = dict(final or {"status": "infra_error", "reason": "no block executed"})
    combined = {"privileged_access": [], "events": [], "blocks": [], "marks": [], "api_calls": []}
    components = []
    for step, segment in zip(steps, segments):
        offset = segment["tick0"]
        step_dir = Path(step["attempt_dir"])
        component = {"source": str(step_dir / "program.py"),
                     "code_hash": sha256((step_dir / "program.py").read_text()),
                     "tick0": offset, "tick1": segment["tick1"],
                     "step": step["blockwise_step"]}
        components.append(component)
        for key, merged_values in combined.items():
            values = step.get(key, [])
            if key == "api_calls":
                path = step_dir / "suffix/api_calls.jsonl"
                values = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
            for value in values:
                if not isinstance(value, dict):
                    continue
                item = {**value, "blockwise_step": step["blockwise_step"],
                        "attempt_id": segment["attempt_id"]}
                for tick_key in ("tick", "tick0", "tick1", "start_tick", "end_tick"):
                    if isinstance(item.get(tick_key), int):
                        item[tick_key] += offset
                if key == "blocks":
                    item.update(program_ref=component["source"], code_hash=component["code_hash"])
                merged_values.append(item)
    final.update({key: value for key, value in combined.items() if key != "api_calls"})
    final["p2_access_count"] = sum(int(step.get("p2_access_count", 0)) for step in steps)
    final["perception_observations"] = [{**item,
        "tick": int(item.get("tick", 0)) + segment["tick0"], "attempt_id": segment["attempt_id"]}
        for step, segment in zip(steps, segments) for item in step.get("perception_observations", [])]
    final["code_components"] = components
    with (output / "api_calls.jsonl").open("w") as handle:
        for item in combined["api_calls"]:
            handle.write(json.dumps(item) + "\n")
    final.update(attempt_id=f"{cell.get('cell_id', 'cell')}-blockwise", attempt_kind="initial",
                 generation_mode="blockwise", segments=segments, blockwise_steps=steps,
                 generations=generations, attempt_dir=str(output))
    final.update(executor.information_access(cell))
    final["cost"] = {**cost, "sim_seconds": sum(cost[k] for k in
        ("ticks", "prefix_replay_ticks", "verification_ticks")) / 250,
        "wall_seconds": time.monotonic() - start}
    success = final.get("status") == "valid" and final.get("success") is True
    outcome = ("first_success" if success else "complete_fail") if final.get("status") == "valid" else None
    replay = final.get("replay", {})
    result = {**{k: cell[k] for k in ("task", "seed", "embodiment", "split", "sample_idx", "item_id", "group") if k in cell},
        "backend": "robotwin2", "provider": executor.config.get("generation", {}).get("provider"),
        **executor.information_access(cell),
        "generator_config_hash": sha256(cell.get("generator_config", options.get("generator_spec", {}))),
        "status": final.get("status", "infra_error"), "executed": final.get("executed", bool(steps)),
        "execution_complete": final.get("status") == "valid", "success": success,
        "initial_success": success, "recovered": False, "outcome": outcome,
        "complete_fail": final.get("status") == "valid" and not success, "verdict": final.get("verdict"), "attempts": [final],
        "failure": final.get("failure"), "replay": replay,
        "replay_digest_match": replay.get("digest_match"),
        "replay_state_match": (replay.get("digest_match") is True or replay.get("state_match") is True)
                              if replay.get("status") == "valid" else None,
        "replay_verdict_match": replay.get("verdict_match"), "cost": final["cost"]}
    write_json(output / "attempt.json", final)
    write_json(output / "outcomes.json", {final["attempt_id"]: {"outcome": outcome, "root_outcome": outcome}})
    write_json(output / "execution_result.json", result)
    return result
