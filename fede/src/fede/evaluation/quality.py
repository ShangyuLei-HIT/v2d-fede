"""Root-level quality accounting over a frozen, receipt-verified collection.

Callers must supply rows read from verified campaign receipts. This module never
runs an evaluator, relabels an invalid attempt, or substitutes expert episodes
for generated trajectories. Stream diagnostics describe motion, not a learned
or subjective quality score.
"""
from __future__ import annotations

import csv
import html
import json
import math
import os
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from .campaign import validate_nonexecuted_failure, write_json

_HZ = 250


def _success(row):
    return (row.get("status") == "valid" and row.get("success") is not False
            and row.get("verdict", {}).get("hb_strict") == "success")


def _replay(row, *, equivalent=False):
    replay = row.get("replay") or {}
    return (row.get("status") == "valid" and row.get("executed") is not False
            and replay.get("status") == "valid" and replay.get("fresh_worker") is True
            and replay.get("verdict_match") is True
            and all(row.get("verdict", {}).get(key) in {"success", "fail"}
                    and replay.get("verdict", {}).get(key) == row["verdict"][key]
                    for key in ("hb_strict", "rt_native"))
            and (replay.get("digest_match") is True
                 or equivalent and replay.get("state_match") is True))


def _stream_quality(attempt, *, timestep=1 / _HZ):
    if not attempt or attempt.get("executed") is False:
        return {"status": "not_applicable", "reason": "no physical execution"}
    reference = attempt.get("stream_ref")
    if not reference and attempt.get("attempt_dir"):
        reference = str(Path(attempt["attempt_dir"]) / "stream.npz")
    if not reference:
        return {"status": "unavailable", "reason": "stream reference missing"}
    result = {"path": str(reference)}
    try:
        import numpy as np

        path = Path(reference)
        # Bound decompression before reading native arrays; no object unpickling.
        with zipfile.ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 512 * 1024 ** 2:
                raise ValueError("stream exceeds 512 MiB diagnostic limit")
        with np.load(path, allow_pickle=False) as data:
            tick = np.asarray(data["tick"])
            qpos = np.asarray(data["qpos"], dtype=float)
            drive = np.asarray(data["drive_pos"], dtype=float)
            if (tick.ndim != 1 or len(tick) < 2 or len(tick) > 500_000
                    or qpos.ndim != 2 or len(qpos) != len(tick) or not qpos.shape[1]
                    or drive.shape != qpos.shape):
                raise ValueError("stream requires aligned tick/qpos/drive_pos arrays and at least two rows")
            finite_fields = []
            for name in ("tick", "qpos", "qvel", "drive_pos", "drive_vel", "qf"):
                if name in data:
                    array = np.asarray(data[name])
                    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
                        raise ValueError(f"nonfinite or nonnumeric {name}")
                    if len(array) != len(tick):
                        raise ValueError(f"unaligned {name}")
                    finite_fields.append(name)
            if not np.equal(tick, np.floor(tick)).all() or not np.equal(np.diff(tick), 1).all():
                raise ValueError("stream ticks are not contiguous integers")
            # Finite inputs can still overflow during differences, squared norms,
            # or accumulation. Such a stream is invalid diagnostic evidence, not
            # a reason to abort reporting every other collected trajectory.
            with np.errstate(over="raise", invalid="raise"):
                steps = np.linalg.norm(np.diff(qpos, axis=0), axis=1)
                motion = {
                    "configuration_endpoint_l2": float(np.linalg.norm(qpos[-1] - qpos[0])),
                    "configuration_path_l2": float(steps.sum()),
                    "configuration_max_step_l2": float(steps.max()),
                    "duration_seconds": len(tick) * timestep,
                }
            if not all(math.isfinite(value) for value in motion.values()):
                raise ValueError("nonfinite derived stream diagnostic")
            limits = attempt.get("joint_limits")
            within_limits = None
            if limits is not None:
                limits = np.asarray(limits, dtype=float)
                if limits.shape != (qpos.shape[1], 2) or not np.isfinite(limits).all():
                    raise ValueError("invalid recorded joint limits")
                within_limits = bool(((qpos >= limits[:, 0] - 1e-6)
                                      & (qpos <= limits[:, 1] + 1e-6)).all())
            result.update(status="valid" if within_limits is not False else "invalid",
                rows=len(tick), first_tick=int(tick[0]), last_tick=int(tick[-1]),
                contiguous_ticks=True, finite_fields=finite_fields,
                **motion, physics_timestep_seconds=timestep,
                joint_limits_checked=limits is not None,
                within_recorded_joint_limits=within_limits,
                motion_units="Joint configuration units; mixed revolute/prismatic units, not metres or a quality score.")
            if within_limits is False:
                result["reason"] = "recorded joint limit exceeded"
    except (OSError, ValueError, KeyError, TypeError, FloatingPointError, OverflowError, zipfile.BadZipFile) as exc:
        result.update(status="invalid" if Path(reference).exists() else "unavailable",
                      reason=f"{type(exc).__name__}: {exc}")
    return result


def _rate(records, key, *, denominator, samples, tasks):
    groups = defaultdict(list)
    for row in records:
        if denominator(row):
            groups[row["task"]].append(float(bool(row[key])))
    groups = dict(sorted(groups.items()))
    n = sum(map(len, groups.values()))
    base = {"n": n, "tasks": len(groups), "excluded_tasks": sorted(set(tasks) - set(groups)),
            "method": "hierarchical_task_cluster_bootstrap", "confidence": 0.95}
    if not n:
        empty = {"estimate": None, "lo": None, "hi": None}
        return {**base, "numerator": 0, "macro": dict(empty), "micro": dict(empty)}
    names = list(groups)
    numerator = int(sum(sum(v) for v in groups.values()))
    macro = sum(sum(v) / len(v) for v in groups.values()) / len(groups)
    rng = random.Random(0)
    macros, micros = [], []
    for _ in range(samples):
        total, count, means = 0.0, 0, 0.0
        for _ in names:
            values = groups[rng.choice(names)]
            hits = sum(rng.choice(values) for _ in values)
            total += hits
            count += len(values)
            means += hits / len(values)
        macros.append(means / len(names))
        micros.append(total / count)

    def interval(values, estimate):
        values.sort()
        return {"estimate": estimate, "lo": values[int(.025 * samples)],
                "hi": values[min(samples - 1, int(.975 * samples))]}
    return {**base, "numerator": numerator, "bootstrap_samples": samples,
            "macro": interval(macros, macro), "micro": interval(micros, numerator / n)}


def _cost(rows):
    totals = Counter()
    missing = 0
    logical = Counter()
    logical_fallback_rows = 0
    billed_missing_rows = 0
    for row in rows:
        cost = row.get("cost")
        if not isinstance(cost, dict):
            missing += 1
            continue
        billed_missing_rows += any(key not in cost for key in ("input_tokens", "output_tokens"))
        logical_fallback_rows += any("logical_" + key not in cost for key in ("input_tokens", "output_tokens"))
        for key in ("input_tokens", "output_tokens"):
            value = cost.get("logical_" + key, cost.get(key, 0))
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                logical[key] += value
        for key, value in cost.items():
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                totals[key] += value
    return {"totals": dict(totals), "rows_missing_cost": missing,
            "billed_tokens": {key: totals[key] for key in ("input_tokens", "output_tokens")},
            "billed_token_rows_missing": billed_missing_rows + missing,
            "logical_tokens": dict(logical), "logical_fallback_rows": logical_fallback_rows,
            "logical_source": "Recorded logical tokens, with billed-token lower bounds for legacy rows missing logical fields; cache hits are not evidence of zero logical work.",
            "usd": None, "usd_reason": "No dollar estimate without recorded pricing and billing evidence.",
            "source": "Episode-level recorded cost; never sum episode and child costs together."}


def _provider_cost(cost, ledger):
    """Prefer persistent dispatch accounting over completed-attempt summaries."""
    result = {**cost, "audited_attempt_cost": dict(cost)}
    if ledger is None:
        result.update(provider_ledger=None, actual_dispatches=None,
                      accounting_source="attempt_rows_only; failed provider dispatches may be absent")
        return result
    if isinstance(ledger, dict) and ledger.get("status") in {"busy", "unavailable"}:
        result.update(provider_ledger=dict(ledger), actual_dispatches=None,
                      response_count=None, logical_tokens_complete=False,
                      accounting_source="attempt_rows_only; provider ledger is temporarily " + ledger["status"],
                      ledger_gap={"consistent": None, "tokens_not_attributed_to_attempt_rows": None,
                                  "reserved_calls_without_response": None,
                                  "attempt_rows_missing_cost": cost["rows_missing_cost"],
                                  "interpretation": "Dispatch totals and unrecorded provider usage are unknown until the ledger can be read; audited attempt costs are preserved."})
        return result
    if not isinstance(ledger, dict) or any(type(ledger.get(key)) is not int or ledger[key] < 0
            for key in ("reserved_calls", "response_count", "input_tokens", "output_tokens")):
        raise ValueError("provider ledger summary requires nonnegative integer counters")
    if ledger["response_count"] > ledger["reserved_calls"]:
        raise ValueError("provider ledger responses exceed reserved calls")
    billed = {key: ledger[key] for key in ("input_tokens", "output_tokens")}
    gap = {key: billed[key] - cost["billed_tokens"][key] for key in billed}
    unanswered = ledger["reserved_calls"] - ledger["response_count"]
    result.update(provider_ledger=dict(ledger), actual_dispatches=ledger["reserved_calls"],
        response_count=ledger["response_count"], billed_tokens=billed,
        totals={**cost["totals"], **billed}, billed_token_rows_missing=None,
        accounting_source="provider_ledger; E0 calibration makes no model requests",
        ledger_gap={"tokens_not_attributed_to_attempt_rows": gap,
                    "reserved_calls_without_response": unanswered,
                    "attempt_rows_missing_cost": cost["rows_missing_cost"],
                    "consistent": all(value >= 0 for value in gap.values()),
                    "interpretation": "Ledger response tokens include gate repairs preceding failed generation. Reservations without responses still consume dispatch budget; their token billing is unknown, not zero."},
        logical_tokens_complete=not (unanswered or any(gap.values()) or cost["rows_missing_cost"]
                                    or cost["logical_fallback_rows"]),
        logical_source="Attempt-recorded logical tokens only; lower bound when the provider ledger contains unmatched requests/responses or legacy rows lack logical fields. Failed generation can leave logical usage unknown.",
        usd=None, usd_reason="Token usage and dispatch reservations do not establish a dollar bill; no price is assumed.")
    return result


def _media_check(media):
    references = {key: media.get(key) for key in ("video", "hdf5", "observation_ref")}
    available = {}
    for key, value in references.items():
        try:
            available[key] = bool(value and Path(value).is_file() and Path(value).stat().st_size)
        except (OSError, TypeError):
            available[key] = False
    return {"reported_status": media.get("status", "missing"), "files_available": available,
            "usable": media.get("status") in {"valid", "pass", "complete"} and all(available.values())}


def build_quality_report(rows, expected_cells, *, metadata=None, bootstrap_samples=10000):
    """Summarize one generated root per item, separately from paired E0 evidence."""
    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    cells, rows = [dict(c) for c in expected_cells], [dict(r) for r in rows]
    metadata = dict(metadata or {})
    media_required = metadata.get("media_required", True) is not False
    expected = {c["cell_id"]: c for c in cells}
    if not cells or len(expected) != len(cells):
        raise ValueError("expected_cells must be nonempty and have unique cell IDs")
    actual = {}
    for row in rows:
        cid = row["cell_id"]
        if cid not in expected or cid in actual:
            raise ValueError("unexpected or duplicate observed cell")
        if any(row.get(key) != expected[cid].get(key) for key in
               ("task", "seed", "embodiment", "group", "item_id")):
            raise ValueError("observed row differs from frozen cell identity")
        actual[cid] = row
    generated = [c for c in cells if c["group"] != "E0"]
    if not generated or len({c["item_id"] for c in generated}) != len(generated):
        raise ValueError("quality collection requires one generated root cell per item")
    experts = {c["item_id"]: c for c in cells if c["group"] == "E0"}
    if len(experts) != len(cells) - len(generated):
        raise ValueError("duplicate E0 calibration item")
    for cell in generated:
        expert = experts.get(cell["item_id"])
        if expert and any(expert.get(key) != cell.get(key) for key in ("task", "seed", "embodiment")):
            raise ValueError("paired E0 item differs in task, seed, or embodiment")
    records, generated_rows, expert_rows, all_attempts = [], [], [], []
    evidence_errors, models = [], Counter()
    stream_cache = {}
    for cell in generated:
        row = actual.get(cell["cell_id"])
        expert_cell = experts.get(cell["item_id"])
        expert = actual.get(expert_cell["cell_id"]) if expert_cell else None
        if row:
            generated_rows.append(row)
        if expert:
            expert_rows.append(expert)
        attempts = list(row.get("attempts", [])) if row else []
        if row and row.get("status") == "valid":
            validate_nonexecuted_failure(row, episode=True)
        roots = [a for a in attempts if a.get("attempt_kind") == "initial"]
        root = roots[0] if len(roots) == 1 else {}
        errors = []
        if row and row.get("status") == "valid" and len(roots) != 1:
            errors.append("valid generated cell must retain exactly one initial root")
        ids = [a.get("attempt_id") for a in attempts]
        if len(ids) != len(set(ids)) or any(not value for value in ids):
            errors.append("missing or duplicate attempt IDs")
        by_id = {a.get("attempt_id"): a for a in attempts}
        for attempt in attempts:
            if attempt.get("attempt_kind") != "recovery":
                continue
            ancestor, seen = attempt, set()
            while ancestor.get("parent_attempt_id") in by_id and ancestor.get("parent_attempt_id") not in seen:
                parent_id = ancestor["parent_attempt_id"]
                seen.add(parent_id)
                ancestor = by_id[parent_id]
            if not root or ancestor is not root:
                errors.append("recovery branch is orphaned or cyclic")
        successes = [a for a in attempts if _success(a)]
        media = dict(row.get("quality_media") or {}) if row else {}
        selected = next((a for a in attempts if a.get("attempt_id") == media.get("attempt_id")), None)
        if media.get("attempt_id") and selected is None:
            errors.append("quality_media references an unknown attempt")
        selected = selected or (successes[0] if successes else root)
        valid = bool(row and row.get("status") == "valid" and root.get("status") == "valid" and not errors)
        initial, ultimate = valid and _success(root), valid and bool(successes)
        recovered = valid and not initial and any(_success(a) for a in attempts if a.get("attempt_kind") == "recovery")
        if row and row.get("status") == "valid" and any(
                row.get(key) is not None and bool(row[key]) != value
                for key, value in (("initial_success", initial), ("success", ultimate), ("recovered", recovered))):
            errors.append("episode outcome disagrees with recorded attempt tree")
            valid = initial = ultimate = recovered = False
        for attempt in attempts:
            all_attempts.append(attempt)
            if attempt.get("model_id"):
                models[str(attempt["model_id"])] += 1
        timestep = media.get("physics_timestep_seconds", metadata.get("physics_timestep_seconds", 1 / _HZ))
        if type(timestep) not in (int, float) or not math.isfinite(timestep) or timestep <= 0:
            raise ValueError("physics timestep must be finite and positive")
        cache_key = (selected.get("stream_ref"), selected.get("attempt_dir"), selected.get("attempt_id"), timestep) if selected else None
        if cache_key not in stream_cache:
            stream_cache[cache_key] = _stream_quality(selected, timestep=timestep)
        stream = stream_cache[cache_key]
        media_check = _media_check(media)
        strict = bool(valid and _replay(selected) and stream.get("status") == "valid" and not errors)
        equivalent = bool(valid and _replay(selected, equivalent=True) and stream.get("status") == "valid" and not errors)
        physical_attempts = sum(a.get("executed") is not False and bool(a.get("stream_ref")) for a in attempts)
        budget_attempts = sum(a.get("status") == "budget_exhausted"
                              or (a.get("failure") or {}).get("type") == "budget_exhausted" for a in attempts)
        budget_stopped = bool(row and (row.get("status") == "budget_exhausted"
                              or (row.get("episode_budget") or {}).get("stopped") is True
                              or budget_attempts))
        if errors:
            evidence_errors.append({"cell_id": cell["cell_id"], "errors": errors})
        record = {key: cell.get(key) for key in ("cell_id", "item_id", "task", "seed", "embodiment", "group", "split")}
        record.update(observed=row is not None, status=row.get("status") if row else "pending",
            execution_complete=bool(row and row.get("execution_complete") is not False),
            valid=valid, initial_success=bool(initial), ultimate_success=bool(ultimate),
            recovered=bool(recovered), complete_fail=bool(valid and not ultimate),
            expert_observed=expert is not None, expert_valid=bool(expert and _success(expert)),
            root_failure=(root.get("failure") or {}).get("type", (row.get("failure") or {}).get("type") if row else None),
            recoverable=bool((root.get("failure") or {}).get("recoverable")),
            recovery_launched=any(a.get("attempt_kind") == "recovery" for a in attempts),
            attempts=len(attempts), recovery_attempts=sum(a.get("attempt_kind") == "recovery" for a in attempts),
            physical_attempts=physical_attempts,
            nonexecuted_attempts=sum(a.get("executed") is False for a in attempts),
            budget_exhausted=budget_stopped,
            budget_preexecution=budget_stopped and not physical_attempts,
            budget_exhausted_attempts=budget_attempts,
            physics_invalid=root.get("status") == "physics_invalid"
                or (root.get("failure") or {}).get("type") == "physics_invalid"
                or bool(row and row.get("status") == "physics_invalid"),
            infra_affected=bool(row and row.get("status") in {"infra_error", "unavailable"})
                or any(a.get("status") in {"infra_error", "unavailable"} for a in attempts),
            selected_attempt_id=selected.get("attempt_id") if selected else None,
            verified_usable=strict, state_equivalent_usable=equivalent,
            media=media, media_check=media_check, stream_quality=stream, evidence_errors=errors)
        records.append(record)
    tasks = sorted({c["task"] for c in generated})
    eligible = lambda r: r["valid"]
    paired = lambda r: r["valid"] and r["expert_valid"]
    failed = lambda r: r["valid"] and not r["initial_success"]
    all_roots = lambda r: True
    rates = {}
    for name, key, denominator in (
        ("valid_initial_success", "initial_success", eligible),
        ("valid_ultimate_success", "ultimate_success", eligible),
        ("valid_complete_fail", "complete_fail", eligible),
        ("recovery_itt", "recovered", failed),
        ("recovery_recoverable", "recovered", lambda r: failed(r) and r["recoverable"]),
        ("recovery_launched", "recovered", lambda r: failed(r) and r["recovery_launched"]),
        ("expert_paired_initial_success", "initial_success", paired),
        ("expert_paired_ultimate_success", "ultimate_success", paired),
        ("expert_paired_recovery_itt", "recovered", lambda r: paired(r) and not r["initial_success"]),
        ("initial_success_per_planned_root", "initial_success", all_roots),
        ("ultimate_success_per_planned_root", "ultimate_success", all_roots),
        ("verified_usable_per_planned_root", "verified_usable", all_roots),
        ("state_equivalent_usable_per_planned_root", "state_equivalent_usable", all_roots)):
        rates[name] = _rate(records, key, denominator=denominator, samples=bootstrap_samples, tasks=tasks)
    by_task = []
    for task in tasks:
        items = [r for r in records if r["task"] == task]
        counts = {key: sum(bool(r[key]) for r in items) for key in (
            "observed", "valid", "initial_success", "ultimate_success", "recovered", "complete_fail",
            "verified_usable", "state_equivalent_usable", "expert_observed", "expert_valid")}
        counts.update(task=task, planned=len(items), failed_roots=sum(failed(r) for r in items),
                      execution_incomplete=sum(r["observed"] and not r["execution_complete"] for r in items),
                      media_usable=sum(r["media_check"]["usable"] for r in items),
                      nonexecuted_roots=sum(r["valid"] and not r["physical_attempts"] for r in items),
                      physics_invalid_roots=sum(r["physics_invalid"] for r in items),
                      infra_affected_roots=sum(r["infra_affected"] for r in items),
                      budget_exhausted_roots=sum(r["budget_exhausted"] for r in items),
                      budget_preexecution_roots=sum(r["budget_preexecution"] for r in items),
                      budget_exhausted_attempts=sum(r["budget_exhausted_attempts"] for r in items),
                      statuses=dict(Counter(r["status"] for r in items)))
        by_task.append(counts)
    counts = {key: sum(bool(r[key]) for r in records) for key in (
        "observed", "valid", "initial_success", "ultimate_success", "recovered", "complete_fail",
        "verified_usable", "state_equivalent_usable", "expert_observed", "expert_valid")}
    counts.update(planned=len(generated), tasks=len(tasks), expected_cells=len(cells), observed_cells=len(rows),
                  pending_cells=len(cells) - len(rows), pending_roots=len(generated) - counts["observed"],
                  failed_roots=sum(failed(r) for r in records),
                  execution_incomplete=sum(r["observed"] and not r["execution_complete"] for r in records),
                  media_usable=sum(r["media_check"]["usable"] for r in records),
                  nonexecuted_roots=sum(r["valid"] and not r["physical_attempts"] for r in records),
                  physics_invalid_roots=sum(r["physics_invalid"] for r in records),
                  infra_affected_roots=sum(r["infra_affected"] for r in records),
                  budget_exhausted_roots=sum(r["budget_exhausted"] for r in records),
                  budget_preexecution_roots=sum(r["budget_preexecution"] for r in records),
                  budget_exhausted_attempts=sum(r["budget_exhausted_attempts"] for r in records),
                  generated_attempts=len(all_attempts),
                  recovery_attempts=sum(r["recovery_attempts"] for r in records),
                  physical_attempts=sum(r["physical_attempts"] for r in records))
    collection_done = len(actual) == len(expected)
    acceptance_reasons = []
    for condition, reason in (
        (not collection_done, "missing_cell_receipts"),
        (counts["valid"] != counts["planned"], "generated_roots_not_all_valid"),
        (bool(counts["execution_incomplete"]), "generated_execution_incomplete"),
        (bool(counts["infra_affected_roots"]), "generated_infrastructure_unresolved"),
        (counts["verified_usable"] != counts["planned"], "strict_verified_usable_shortfall"),
        (media_required and counts["media_usable"] != counts["planned"], "verified_media_shortfall"),
        (any(r.get("status") not in {"valid", "invalid_expert", "invalid_setup"}
             or r.get("execution_complete") is False for r in expert_rows), "calibration_incomplete_or_invalid"),
        (bool(evidence_errors), "evidence_inconsistent")):
        if condition:
            acceptance_reasons.append(reason)
    accepted = not acceptance_reasons
    costs = {"generated": _provider_cost(_cost(generated_rows), metadata.get("provider_ledger")),
             "calibration": _cost(expert_rows)}
    if costs["generated"].get("ledger_gap", {}).get("consistent", True) is False:
        acceptance_reasons.append("provider_cost_ledger_inconsistent")
        accepted = False
    if (costs["generated"].get("provider_ledger") or {}).get("status") in {"busy", "unavailable"}:
        acceptance_reasons.append("provider_cost_ledger_unavailable")
        accepted = False
    replay_eligible = [a for a in all_attempts if a.get("execution_status", a.get("status")) == "valid"
                       and a.get("executed") is not False]
    replay_counts = {"eligible_physical_attempts": len(replay_eligible),
                     "raw_digest_verified": sum(_replay(a) for a in replay_eligible),
                     "state_equivalence_verified": sum(_replay(a, equivalent=True) for a in replay_eligible),
                     "nonexecuted_excluded": sum(a.get("executed") is False for a in all_attempts)}
    status = "partial" if not collection_done else "complete" if accepted else "observed_not_accepted"
    conclusion_final = collection_done and not counts["infra_affected_roots"] and not any(
        r.get("status") in {"infra_error", "unavailable"} for r in expert_rows)
    if not conclusion_final:
        conclusion = (f"结果仍有未决项：生成根节点已观测 {counts['observed']}/{counts['planned']}，"
                      f"全部配对单元 {len(rows)}/{len(cells)}，基础设施问题涉及 {counts['infra_affected_roots']} 个根节点，"
                      f"预算停止涉及 {counts['budget_exhausted_roots']} 个根节点（执行前 {counts['budget_preexecution_roots']} 个）。"
                      "当前结果不能作为全量质量结论。")
    else:
        conclusion = (f"已观测全部 {counts['planned']} 个生成根节点（{len(tasks)} 个任务）；"
                      f"有效 {counts['valid']}，初始成功 {counts['initial_success']}，"
                      f"最终成功 {counts['ultimate_success']}，恢复成功 {counts['recovered']}/"
                      f"{counts['failed_roots']} 个有效失败根节点。严格回放且流可用 {counts['verified_usable']}/"
                      f"{counts['planned']}，媒体可用 {counts['media_usable']}/{counts['planned']}。"
                      f"预算停止 {counts['budget_exhausted_roots']} 个（执行前 {counts['budget_preexecution_roots']} 个）。"
                      + ("通过本次数据完整性验收；成功率见任务宏平均及置信区间。" if accepted else
                         "未通过本次数据完整性验收；失败和无效样本均保留。"))
    return {"schema": "fede.quality.v1", "status": status, "collection_done": collection_done,
        "campaign_acceptance": accepted, "acceptance_reasons": acceptance_reasons,
        "metadata": metadata, "media_required": media_required,
        "counts": counts, "rates": rates, "tasks": by_task,
        "records": records, "cost": costs, "models": dict(models), "evidence_errors": evidence_errors,
        "attempt_replay": replay_counts, "conclusion_final": conclusion_final,
        "generated_statuses": dict(Counter(r["status"] for r in records)),
        "attempt_statuses": dict(Counter(a.get("status", "missing") for a in all_attempts)),
        "root_failure_types": dict(Counter(r["root_failure"] or "unknown" for r in records
                                           if r["observed"] and not r["initial_success"])),
        "conclusion": conclusion,
        "interpretation": {
            "unit": "One generated logical root per frozen item; E0 calibration and recovery branches are not extra generated samples.",
            "valid": "Valid generated episode with one retained valid initial root, including nonexecuted code_contract failures.",
            "itt": "Recovered roots / all valid initially failed roots, including unrecoverable and unlaunched failures; each root counted once.",
            "planned": "Per-planned-root success is observed yield; pending/invalid roots are not called valid model failures.",
            "budget": "Budget stops are normal policy termination, remain in planned denominators, and are separate from infrastructure failures. Preexecution stops have no physical attempt; stops after execution retain the real attempt outcome and valid-root denominator. A budget stop alone does not invalidate existing evidence or acceptance.",
            "partial": "Rates are observed interim estimates when receipts or execution are incomplete; no completed experiment conclusion.",
            "verified_usable": "Selected valid physical attempt with fresh-worker raw digest and both-verdict match, and finite contiguous native stream.",
            "state_equivalence": "Separately accepts recorded state_match; never rewrites raw digest mismatch.",
            "media": "Runner-reported verified render/export plus existing nonempty video/HDF5/observation files; not a subjective visual score.",
            "ci": "95% hierarchical task-cluster bootstrap; macro gives each represented task equal weight, micro weights valid roots. Missing tasks are listed.",
            "generalization": "A collection across all tasks is not an untouched held-out generalization claim."}}


def _fraction(numerator, denominator):
    return f"{numerator}/{denominator} ({100 * numerator / denominator:.1f}%)" if denominator else "— (0 denominator)"


def write_quality_report(report, output_dir):
    """Write evidence JSON, task CSV, readable Markdown, and a video-linked HTML."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "quality.json", report)
    fields = ("task", "planned", "observed", "valid", "initial_success", "ultimate_success", "recovered",
              "failed_roots", "verified_usable", "state_equivalent_usable", "media_usable", "expert_valid",
              "complete_fail", "nonexecuted_roots", "physics_invalid_roots", "infra_affected_roots",
              "budget_exhausted_roots", "budget_preexecution_roots", "budget_exhausted_attempts", "execution_incomplete")
    with (output / "quality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["tasks"])
    lines = ["# RoboTwin 生成轨迹质量", "", report["conclusion"], "",
             f"采集完成：`{report['collection_done']}`；完整性验收：`{report['campaign_acceptance']}`。", "",
             "| 指标 | 任务宏平均 [95% CI] | 微平均 [95% CI] | 分子/分母 |", "|---|---:|---:|---:|"]

    def interval(value):
        if value["estimate"] is None:
            return "—"
        return f"{100 * value['estimate']:.1f}% [{100 * value['lo']:.1f}, {100 * value['hi']:.1f}]"
    for key, value in report["rates"].items():
        lines.append(f"| {key} | {interval(value['macro'])} | {interval(value['micro'])} | {value['numerator']}/{value['n']} |")
    lines += ["", "| 任务 | 观测/计划 | 有效 | 初始成功/有效 | 最终成功/有效 | 恢复/失败根 | 严格可用/计划 | 媒体/计划 | 预算停止（执行前） |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["tasks"]:
        lines.append(f"| {row['task']} | {row['observed']}/{row['planned']} | {row['valid']} | "
                     f"{_fraction(row['initial_success'], row['valid'])} | {_fraction(row['ultimate_success'], row['valid'])} | "
                     f"{_fraction(row['recovered'], row['failed_roots'])} | {row['verified_usable']}/{row['planned']} | {row['media_usable']}/{row['planned']} | "
                     f"{row['budget_exhausted_roots']}（{row['budget_preexecution_roots']}） |")
    lines += ["", "验收未满足项：" + (", ".join(report["acceptance_reasons"]) or "无"), "",
              "E0 不计入生成成功率；失败样本保留；静态拒绝没有物理轨迹。位移诊断是关节空间量，不是主观质量分。", ""]
    (output / "quality.md").write_text("\n".join(lines), encoding="utf-8")

    def esc(value):
        return html.escape(str(value), quote=True)

    def link(reference, label):
        if not reference:
            return "—"
        path = Path(reference)
        relative = os.path.relpath(path, output) if path.is_absolute() else str(path)
        return f'<a href="{esc(quote(relative, safe="/"))}">{esc(label)}</a>'

    task_table = "".join("<tr>" + "".join(f"<td>{esc(row[key])}</td>" for key in fields) + "</tr>"
                         for row in report["tasks"])
    episode_rows = []
    for row in report["records"]:
        media = row["media"]
        video = link(media.get("video"), "视频")
        if media.get("video"):
            path = Path(media["video"])
            relative = os.path.relpath(path, output) if path.is_absolute() else str(path)
            video += f'<video controls preload="none" width="320" src="{esc(quote(relative, safe="/"))}"></video>'
        cells = [esc(row["task"]), esc(row["seed"]), esc(row["status"]),
                 esc(row["budget_exhausted"]),
                 esc(row["root_failure"] or "—"), esc(row["initial_success"]), esc(row["ultimate_success"]),
                 esc(row["verified_usable"]), esc(row["state_equivalent_usable"]), video,
                 link(media.get("hdf5"), "HDF5"), esc(media.get("reason", ""))]
        episode_rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>")
    metrics = "".join(f"<tr><td>{esc(key)}</td><td>{esc(interval(value['macro']))}</td>"
                      f"<td>{esc(interval(value['micro']))}</td><td>{value['numerator']}/{value['n']}</td></tr>"
                      for key, value in report["rates"].items())
    page = ("<!doctype html><html lang='zh'><meta charset='utf-8'><title>RoboTwin 轨迹质量</title>"
            "<style>body{font:15px system-ui;margin:30px;color:#18222a}table{border-collapse:collapse;margin:20px 0}"
            "th,td{border:1px solid #ccd2d8;padding:8px;text-align:left}th{background:#eef2f6}video{display:block}"
            "pre{white-space:pre-wrap}</style><h1>RoboTwin 生成轨迹质量</h1>"
            f"<p>{esc(report['conclusion'])}</p><p>采集完成：{report['collection_done']}；完整性验收：{report['campaign_acceptance']}</p>"
            "<h2>总体统计</h2><table><tr><th>指标</th><th>任务宏平均 [95% CI]</th><th>微平均 [95% CI]</th><th>分子/分母</th></tr>"
            + metrics + "</table><h2>逐任务</h2><table><tr>"
            + "".join(f"<th>{esc(key)}</th>" for key in fields) + "</tr>" + task_table
            + "</table><h2>全部生成根节点（含失败）</h2><table><tr>"
            + "".join(f"<th>{esc(key)}</th>" for key in ("任务", "seed", "状态", "预算停止", "根失败类型", "初始成功", "最终成功", "严格可用", "状态等价可用", "视频", "数据", "原因"))
            + "</tr>" + "".join(episode_rows) + "</table><h2>口径与成本</h2><pre>"
            + esc(json.dumps({"interpretation": report["interpretation"], "cost": report["cost"],
                              "models": report["models"], "acceptance_reasons": report["acceptance_reasons"]}, ensure_ascii=False, indent=2))
            + "</pre></html>\n")
    (output / "quality.html").write_text(page, encoding="utf-8")
    return {name: str(output / f"quality.{name}") for name in ("json", "md", "csv", "html")}
