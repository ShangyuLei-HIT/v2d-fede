"""RoboTwin E1: one candidate per round, tested on the same ten seeds.

Vanilla receives no feedback; FB receives execution errors from the previous
round. MM-FB additionally requires an actual visual-feedback callback. A missing
VLM never silently degenerates into the text baseline.
"""
from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

from ..usage import token_cost
from .campaign import CampaignRunner, fingerprint, write_json
from .stats import cluster_bootstrap

PAPER_TASKS = ("place_empty_cup", "stack_blocks_two", "open_microwave", "click_bell",
               "handover_block", "beat_block_hammer", "dump_bin_bigbin",
               "place_object_basket", "stack_blocks_three", "open_laptop")
VARIANTS = ("Vanilla", "FB", "MM-FB")


def _feedback(candidate, rows):
    return {"previous_program": candidate["program"], "execution_feedback": [
        {"seed": row["seed"], "status": row.get("status"),
         "success": row.get("verdict", {}).get("rt_native") == "success",
         "failures": [{"type": (a.get("failure") or {}).get("type"),
                       "error": a.get("error")}
                      for a in row.get("attempts", []) if not a.get("success")]}
        for row in rows]}


async def run_e1_baseline(output, *, generate, evaluate, tasks=PAPER_TASKS,
                          variants=VARIANTS, embodiments=("aloha-agilex",),
                          seeds=tuple(range(10)), max_rounds=5, threshold=0.5,
                          backend="robotwin2", frozen=None, resume=False,
                          multimodal_feedback=None, concurrency=1,
                          bootstrap_samples=10000):
    """Execute the baseline protocol with provider and simulator callbacks.

    generate(cell, directory, feedback=...) returns a JSON candidate containing
    program/model_id/usage. evaluate(candidate, cell, directory) returns a native
    replay-verified row. The candidate is reused unchanged for every round seed.
    """
    tasks, variants, embodiments, seeds = map(tuple, (tasks, variants, embodiments, seeds))
    if not all((tasks, variants, embodiments, seeds)):
        raise ValueError("baseline dimensions must be nonempty")
    if len(seeds) != len(set(seeds)) or any(s < 0 for s in seeds):
        raise ValueError("baseline seeds must be unique and nonnegative")
    if max_rounds < 1 or not 0 < threshold <= 1 or any(v not in VARIANTS for v in variants):
        raise ValueError("invalid baseline rounds, threshold, or variant")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"schema": "fede.e1.protocol.v1", "tasks": tasks, "variants": variants,
                "embodiments": embodiments, "seeds": seeds, "max_rounds": max_rounds,
                "threshold": threshold, "prompt_mode": "rt_taskinfo", "backend": backend,
                "frozen": dict(frozen or {})}
    # Normalize tuples to the representation stored on disk before equality.
    protocol = json.loads(json.dumps(protocol))
    protocol["sha256"] = fingerprint(protocol)
    path = output / "protocol.json"
    if path.exists():
        if not resume:
            raise FileExistsError("baseline exists; use resume")
        if json.loads(path.read_text()) != protocol:
            raise ValueError("baseline protocol changed; use a new campaign")
    else:
        write_json(path, protocol)
    task_results = []
    for variant in variants:
        for embodiment in embodiments:
            for task in tasks:
                scope = output / variant / embodiment / task
                scope.mkdir(parents=True, exist_ok=True)
                visual_reason = ("visual feedback provider missing" if multimodal_feedback is None
                                 else multimodal_feedback.availability()
                                 if hasattr(multimodal_feedback, "availability") else None)
                if variant == "MM-FB" and visual_reason:
                    result = {"task": task, "variant": variant, "embodiment": embodiment,
                              "status": "unsupported", "reason": visual_reason}
                    write_json(scope / "summary.json", result)
                    task_results.append(result)
                    continue
                feedback, rounds = None, []
                for round_index in range(max_rounds):
                    round_dir = scope / f"round-{round_index:02d}"
                    round_dir.mkdir(parents=True, exist_ok=True)
                    cell = {"task": task, "seed": seeds[0], "embodiment": embodiment,
                            "split": "baseline", "eligible_for_rsi_training": False,
                            "sample_idx": round_index, "group": "E1",
                            "baseline_variant": variant, "round_index": round_index,
                            "options": {"prompt_mode": "rt_taskinfo", "recovery": False,
                                        "max_attempts": 1, "reset_limit": 1}}
                    generation_context = fingerprint({"protocol": protocol["sha256"],
                                                      "cell": cell, "feedback": feedback})
                    candidate_path = round_dir / "generation_receipt.json"
                    try:
                        if candidate_path.exists():
                            receipt = json.loads(candidate_path.read_text())
                            candidate = receipt["candidate"]
                            if (receipt["context_sha256"] != generation_context
                                    or receipt["candidate_sha256"] != fingerprint(candidate)):
                                raise ValueError("baseline candidate/feedback changed")
                        else:
                            candidate = dict(await generate(copy.deepcopy(cell),
                                round_dir / "generation", feedback=feedback))
                            if not isinstance(candidate.get("program"), str):
                                raise ValueError("baseline provider did not return a program")
                            write_json(candidate_path, {"context_sha256": generation_context,
                                "candidate_sha256": fingerprint(candidate), "candidate": candidate})
                        cells = []
                        for seed in seeds:
                            observation = {**cell, "seed": seed}
                            observation["item_id"] = fingerprint({k: observation[k] for k in
                                ("task", "seed", "embodiment", "sample_idx")})
                            observation["cell_id"] = fingerprint(observation)
                            cells.append(observation)

                        async def execute(observation, directory, current_candidate=candidate):
                            return await evaluate(copy.deepcopy(current_candidate), observation, directory)

                        with CampaignRunner(round_dir / "evaluation", cells,
                                frozen={"protocol": protocol["sha256"],
                                        "candidate": fingerprint(candidate)}, backend=backend,
                                resume=resume) as runner:
                            await runner.run(execute, concurrency=concurrency, retry_infra=resume)
                            rows = runner.rows()
                    except (OSError, RuntimeError) as exc:
                        failure = {"round_index": round_index, "status": "infra_error",
                                   "reason": f"{type(exc).__name__}: {exc}"}
                        write_json(round_dir / "error.json", failure)
                        rounds.append(failure)
                        break
                    valid = [r for r in rows if r.get("status") == "valid"]
                    rates = {key: (sum(r["verdict"].get(key) == "success" for r in valid) / len(valid)
                                   if valid else None) for key in ("rt_native", "hb_strict")}
                    complete = (len(valid) == len(seeds)
                                and all(r.get("execution_complete") is not False for r in rows))
                    record = {"round_index": round_index, "status": "valid" if complete else "partial",
                              "valid_seeds": len(valid), "expected_seeds": len(seeds),
                              "rates": rates, "candidate_sha256": fingerprint(candidate),
                              "model_id": candidate.get("model_id"),
                              "provider": candidate.get("provider"),
                              "generation_usage": candidate.get("usage", {}),
                              "generation_logical_usage": candidate.get("logical_usage", candidate.get("usage", {})),
                              "accepted": complete and rates["rt_native"] >= threshold}
                    write_json(round_dir / "summary.json", record)
                    rounds.append(record)
                    # A partial observation is not feedback for another candidate:
                    # seal this round and retry only its missing items on resume.
                    if not complete:
                        break
                    if record["accepted"]:
                        break
                    if variant != "Vanilla":
                        feedback = _feedback(candidate, rows)
                        if variant == "MM-FB":
                            visual = await multimodal_feedback(
                                candidate, rows, round_dir / "visual_feedback")
                            record["visual_feedback"] = {key: visual.get(key) for key in
                                ("status", "model_id", "usage", "billed_usage", "logical_usage", "vlm_called", "reason")}
                            # Older callbacks expose only usage; retain those
                            # counters rather than installing a None override.
                            for key in ("billed_usage", "logical_usage"):
                                if record["visual_feedback"][key] is None:
                                    record["visual_feedback"][key] = visual.get("usage", {})
                            if visual.get("status") != "valid":
                                record.update(status="unavailable", reason="visual feedback unavailable")
                                write_json(round_dir / "summary.json", record)
                                break
                            feedback["visual_observation"] = {
                                "observations": visual["observations"], "privilege": "P0+P1"}
                            write_json(round_dir / "summary.json", record)
                valid_rounds = [r for r in rounds if r["status"] == "valid"]
                result = {"task": task, "variant": variant, "embodiment": embodiment,
                          "status": "valid" if valid_rounds and len(valid_rounds) == len(rounds)
                          else "partial", "rounds": rounds,
                          "accepted": any(r.get("accepted") for r in rounds),
                          "best_rates": {key: max((r["rates"][key] for r in valid_rounds), default=None)
                                         for key in ("rt_native", "hb_strict")}}
                write_json(scope / "summary.json", result)
                task_results.append(result)
    summaries = {}
    for variant in variants:
        for embodiment in embodiments:
            selected = [r for r in task_results if r["variant"] == variant
                        and r["embodiment"] == embodiment and r["status"] == "valid"]
            metrics = {}
            for verdict in ("rt_native", "hb_strict"):
                values = defaultdict(list)
                for row in selected:
                    values[row["task"]].append(row["best_rates"][verdict])
                metrics[verdict] = cluster_bootstrap(values, samples=bootstrap_samples)
            summaries[f"{variant}/{embodiment}"] = {"tasks": len(selected), "metrics": metrics}
    actual_models = sorted({r.get("model_id") for t in task_results for r in t.get("rounds", [])
                            if r.get("model_id")})
    actual_providers = sorted({r.get("provider") for t in task_results for r in t.get("rounds", [])
                               if r.get("provider")})
    vision_models = sorted({r.get("visual_feedback", {}).get("model_id")
        for task in task_results for r in task.get("rounds", [])
        if r.get("visual_feedback", {}).get("model_id")})
    total_usage = {key: sum(int(r.get("generation_usage", {}).get(key, 0))
                           + token_cost(r.get("visual_feedback", {}))[key]
                           for task in task_results for r in task.get("rounds", []))
                   for key in ("input_tokens", "output_tokens")}
    total_logical_usage = {key: sum(int(r.get("generation_logical_usage", r.get("generation_usage", {})).get(key, 0))
                                   + token_cost(r.get("visual_feedback", {}))["logical_" + key]
                                   for task in task_results for r in task.get("rounds", []))
                           for key in ("input_tokens", "output_tokens")}
    full_protocol = (len(seeds) == 10 and max_rounds == 5 and threshold == 0.5
                     and set(tasks) == set(PAPER_TASKS))
    report = {"schema": "fede.e1.report.v1", "protocol_sha256": protocol["sha256"],
              "backend": backend, "split": "baseline", "eligible_for_rsi_training": False,
              "task_results": task_results, "summaries": summaries,
              "status": "complete" if all(r["status"] == "valid" for r in task_results) else "partial",
              "paper_protocol": full_protocol,
              "actual_models": actual_models, "actual_providers": actual_providers,
              "actual_vision_models": vision_models, "total_usage": total_usage,
              "total_billed_usage": total_usage, "total_logical_usage": total_logical_usage,
              "usage_semantics": "billed provider tokens are separate from cache-independent logical policy tokens",
              "paper_comparable": (full_protocol and backend == "robotwin2" and bool(actual_models)
                                   and bool(actual_providers) and "fake" not in actual_providers
                                   and all(r["status"] == "valid" for r in task_results)),
              "paper_comparison": {"status": "model_and_protocol_drift_must_be_reviewed",
                  "vanilla_reference_asr": 0.621,
                  "reference_source": "RoboTwin Table 1/Table 8, 62.1% baseline recorded in FEDE delivery report",
                  "vanilla_delta_pp": {emb: ((summaries.get(f"Vanilla/{emb}", {}).get("metrics", {}).get("rt_native", {}).get("mean") - 0.621) * 100
                      if summaries.get(f"Vanilla/{emb}", {}).get("metrics", {}).get("rt_native", {}).get("mean") is not None else None)
                      for emb in embodiments},
                  "tables": ["Table 1", "Table 8"],
                  "model_drift": "Report actual model_id and provider next to the published model; no inferred equivalence."}}
    write_json(output / "report.json", report)
    return report


async def run_native_baseline(executor, output, **kwargs):
    async def evaluate(candidate, cell, directory):
        cell = copy.deepcopy(cell)
        # Generation is charged once, in the round receipt, rather than ten times.
        cell["options"]["candidate"] = {**candidate, "usage": {}, "logical_usage": {}}
        return await executor.execute_cell(cell, directory)
    owned_visual = None
    if "multimodal_feedback" not in kwargs and executor.config.get("generation", {}).get("vision"):
        from fede.generation.visual_feedback import VisualFeedback
        owned_visual = VisualFeedback(executor, output=output)
        kwargs["multimodal_feedback"] = owned_visual
    try:
        return await run_e1_baseline(output, generate=executor.generate, evaluate=evaluate, **kwargs)
    finally:
        if owned_visual is not None:
            owned_visual.close()
