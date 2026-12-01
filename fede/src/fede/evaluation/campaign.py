"""Frozen, resumable M6 matrices, executed through an isolated backend callback.

The source/config fingerprint and append-only evidence follow the useful parts
of ASPIRE's validation runner. Simulator and provider implementations remain
outside this module; a fake result can never become a native receipt.
"""
from __future__ import annotations

import asyncio
import copy
import fcntl
import hashlib
import json
import math
import os
import sqlite3
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from .artifacts import POLICY, finalize_cell, verify_finalization
from .stats import cluster_bootstrap, mcnemar_exact, paired_cluster_bootstrap
from .taxonomy import split_taxonomy

GROUPS = ("E0", "A", "A_k", "B", "B_prime", "C", "D")
ABLATIONS = ("f2_off", "f3_on", "prompt_p2", "rt_taskinfo", "no_exemplars",
             "n_recovery_1", "n_recovery_5", "blockwise")
DEFAULT_SPLIT = Path(__file__).resolve().parents[3] / "configs/fede/splits/robotwin_v1_30task_stratified.json"
SUCCESS_OUTCOMES = {"first_success", "episode_recovery_success"}


def validate_budget_stop(row):
    if row.get("status") != "budget_exhausted":
        return False
    budget = row.get("episode_budget") or {}
    stops = budget.get("stops", [])
    if (row.get("group") not in {"A_k", "B", "B_prime", "D"}
            or row.get("executed") is not False or row.get("success") is not False
            or row.get("execution_complete") is not True or row.get("attempts") != []
            or row.get("outcome") != "complete_fail" or row.get("verdict")
            or any(row.get(key) for key in ("initial_success", "recovered", "stream_ref", "ticks", "replay"))
            or any(row.get(key) is not None for key in
                   ("replay_digest_match", "replay_state_match", "replay_verdict_match"))
            or budget.get("stopped") is not True or not stops
            or any(type(stop.get("requested")) is not int or type(stop.get("remaining")) is not int
                   or not stop["requested"] > stop["remaining"] >= 0 for stop in stops)):
        raise ValueError("invalid nonexecuted episode budget stop")
    for kind in ("tokens", "sim_ticks"):
        limit = budget.get("limits", {}).get(kind)
        used = budget.get("used", {}).get(kind)
        reserved = budget.get("unsettled_reservations", {}).get(kind)
        if (any(type(value) is not int for value in (limit, used, reserved))
                or limit <= 0 or min(used, reserved) < 0 or used + reserved > limit):
            raise ValueError("invalid episode budget counters")
    return True


def evaluated_policy(row):
    """Budget stops are policy failures in the paired denominator, not physics."""
    return row.get("status") == "valid" or validate_budget_stop(row)


def validate_nonexecuted_failure(row, *, episode=False):
    """A static code rejection is an evaluated failure, never replay evidence."""
    if validate_budget_stop(row):
        return False
    if episode:
        for attempt in row.get("attempts", []):
            if attempt.get("status") == "valid" and attempt.get("executed") is False:
                validate_nonexecuted_failure(attempt)
    if row.get("executed") is not False:
        return False
    replay = row.get("replay") or {}
    cost = row.get("cost") or {}
    feedback_ticks = cost.get("feedback_replay_ticks", 0)
    sim_seconds = cost.get("sim_seconds", 0)
    # F1/F3 may replay the parent before a recovery candidate fails its gate.
    # Preserve that work without treating it as execution of the rejected code.
    feedback_cost_valid = (
        type(feedback_ticks) is int and feedback_ticks >= 0
        and (not feedback_ticks or row.get("attempt_kind") == "recovery")
        and type(sim_seconds) in (int, float) and math.isfinite(sim_seconds)
        and math.isclose(sim_seconds, feedback_ticks / 250, rel_tol=1e-12, abs_tol=1e-12)
        and all(cost.get(k, 0) == 0 for k in
                ("ticks", "prefix_replay_ticks", "verification_ticks")))
    if (row.get("status") != "valid"
            or row.get("failure", {}).get("type") != "code_contract"
            or any(row.get("verdict", {}).get(k) != "fail" for k in ("hb_strict", "rt_native"))
            or row.get("success") is not False
            or any(row.get(k) for k in ("initial_success", "recovered"))
            or row.get("result", row.get("outcome")) in SUCCESS_OUTCOMES
            or replay.get("status") != "not_applicable"
            or replay.get("fresh_worker") not in (None, False)
            or any(replay.get(k) is not None for k in ("digest_match", "state_match", "verdict_match"))
            or any(row.get(k) is not None for k in
                   ("replay_digest_match", "replay_state_match", "replay_verdict_match"))
            or any(row.get(k) for k in ("stream_ref", "action_stream_ref", "trajectory_ref", "ticks", "sim_seconds"))
            or not feedback_cost_valid):
        raise ValueError("invalid nonexecuted code_contract failure evidence")
    if episode:
        attempts = row.get("attempts")
        if not isinstance(attempts, list) or not attempts or not all(
                validate_nonexecuted_failure(a) for a in attempts):
            raise ValueError("nonexecuted episode requires only code_contract attempts")
    return True


def completed_observation(row):
    """Known E0 exclusions finish calibration; infrastructure failures do not."""
    return (row.get("execution_complete") is not False and
            (evaluated_policy(row) or
             row.get("group") == "E0" and row.get("status") in {"invalid_expert", "invalid_setup"}))


def fingerprint(value: Any) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                                 ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_split(path: str | Path = DEFAULT_SPLIT) -> dict[str, Any]:
    split = json.loads(Path(path).read_text())
    tasks = split.get("splits", split.get("tasks"))
    if not isinstance(tasks, dict) or set(tasks) != {"train", "dev", "test"}:
        raise ValueError("split requires train/dev/test task lists")
    if {k: len(v) for k, v in tasks.items()} != {"train": 18, "dev": 6, "test": 6}:
        raise ValueError("formal split requires 18/6/6 tasks")
    if len({t for values in tasks.values() for t in values}) != 30:
        raise ValueError("split tasks must be unique and disjoint")
    ranges = split["seed_ranges"]
    required = {"train": (0, 10000), "seen_task_dev": (20000, 20100),
                "dev": (30000, 30100)}
    if any(tuple(ranges.get(k, ())) != v for k, v in required.items()):
        raise ValueError("seed ranges differ from the registered protocol")
    if ranges["test"][0] < 100000 or ranges["test"][1] <= ranges["test"][0]:
        raise ValueError("test seeds must start at 100000 or later")
    split["splits"] = tasks
    split_taxonomy(split, validate=True)
    return split


def group_options(group: str, *, attempt_budget=7, n_recovery=3,
                  generator_spec=None, ablation=None) -> dict[str, Any]:
    if group not in GROUPS:
        raise ValueError(f"unknown group: {group}")
    if attempt_budget < 1 or n_recovery < 1:
        raise ValueError("attempt and recovery budgets must be positive")
    recovery = group in {"B", "B_prime", "D"}
    rsi = group in {"C", "D"}
    options = {
        "generation_mode": "fresh_repair" if group == "A_k" else "oneshot", "prompt_mode": "instruction",
        "max_attempts": attempt_budget if recovery or group == "A_k" else 1,
        "reset_limit": attempt_budget if group == "A_k" else 1,
        "recovery": recovery, "n_recovery": n_recovery,
        "checkpoint_kinds": (["failure_settled", "pre_failure_block"]
                             if group in {"B_prime", "D"} else ["failure_settled"]),
        "feedback": ["F0", "F1", "F2"], "rsi": rsi,
        "generator_spec": copy.deepcopy(generator_spec or {}) if rsi else {},
        "agent_profile": "offline_data_engine", "prompt_privilege": "P0+P1+P2",
        "exemplar_source": "verified_train",
    }
    if ablation == "f2_off":
        options["feedback"].remove("F2")
    elif ablation == "f3_on":
        options["feedback"].append("F3")
    elif ablation == "prompt_p2":
        options["prompt_privilege"] = "P0+P1+P2"
    elif ablation == "rt_taskinfo":
        options["prompt_mode"] = "rt_taskinfo"
    elif ablation == "no_exemplars":
        options["exemplar_source"] = "none"
    elif ablation in {"n_recovery_1", "n_recovery_5"}:
        options["n_recovery"] = int(ablation.rsplit("_", 1)[-1])
    elif ablation == "blockwise":
        options.update(generation_mode="blockwise", recovery=False, max_attempts=1)
    elif ablation is not None:
        raise ValueError(f"unknown ablation: {ablation}")
    return options


def build_matrix(split: Mapping[str, Any] | None = None, *, partitions=("dev",),
                 seed_count=20, samples=1, groups=GROUPS, include_ablations=False,
                 release=False, generator_spec=None, attempt_budget=7,
                 embodiments=None) -> list[dict[str, Any]]:
    split = dict(split or load_split())
    if seed_count < 1 or samples < 1:
        raise ValueError("seed_count and samples must be positive")
    if "test" in partitions and not release:
        raise ValueError("sealed test may only be evaluated during release")
    if any(g not in GROUPS for g in groups):
        raise ValueError("unknown matrix group; use run_e1_baseline for E1")
    if len(set(groups)) != len(groups):
        raise ValueError("duplicate matrix group")
    cells = []
    for partition in partitions:
        task_split = "train" if partition == "seen_task_dev" else partition
        start, end = split["seed_ranges"][partition]
        if start + seed_count > end:
            raise ValueError("requested seeds exceed the frozen split interval")
        for task in split["splits"][task_split]:
            for seed in range(start, start + seed_count):
                for embodiment in embodiments or split["embodiments"]:
                    for sample_idx in range(samples):
                        identity = {"task": task, "seed": seed, "embodiment": embodiment,
                                    "split": partition, "sample_idx": sample_idx}
                        item_id = fingerprint(identity)
                        selections = [(group, None) for group in groups
                                      if group != "E0" or sample_idx == 0]
                        if include_ablations:
                            selections += [("A" if a == "blockwise" else "D", a) for a in ABLATIONS]
                        for group, ablation in selections:
                            cell = {**identity, "item_id": item_id, "group": group,
                                    "family": split.get("families", {}).get(task, []),
                                    "ablation": ablation,
                                    "options": group_options(
                                        group, attempt_budget=attempt_budget,
                                        generator_spec=generator_spec, ablation=ablation)}
                            cell["cell_id"] = fingerprint(cell)
                            cells.append(cell)
    return cells


def _artifact_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _read_receipt(root, relative, *, plan_hash, require_finalization):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("unsafe campaign receipt path")
    receipt = json.loads(path.read_text())
    if receipt["plan_sha256"] != plan_hash:
        raise ValueError("receipt plan hash mismatch")
    actual = fingerprint({k: v for k, v in receipt.items() if k != "sha256"})
    if actual != receipt["sha256"]:
        raise ValueError("receipt content hash mismatch")
    for name, digest in receipt["artifacts"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"missing or unsafe campaign artifact: {name}")
        if _artifact_hash(path) != digest:
            raise ValueError(f"campaign artifact changed: {name}")
    verify_finalization(root, receipt, required=require_finalization)
    if receipt["row"].get("status") == "valid":
        validate_nonexecuted_failure(receipt["row"], episode=True)
    return receipt["row"]


def read_receipt(output, relative):
    """Read-only verification for consumers reusing a native evidence receipt.

    This does not acquire a writer lock, create a database, or mutate a frozen
    campaign. Consumers must still bind the returned row to their own item.
    """
    root = Path(output).resolve()
    plan = json.loads((root / "plan.json").read_text())
    plan_hash = fingerprint({k: v for k, v in plan.items() if k != "sha256"})
    if plan_hash != plan["sha256"]:
        raise ValueError("campaign plan hash mismatch")
    row = _read_receipt(root, relative, plan_hash=plan_hash,
                        require_finalization=plan.get("artifact_policy") == POLICY)
    if row.get("cell_id") not in {c["cell_id"] for c in plan["cells"]}:
        raise ValueError("receipt is not bound to a frozen campaign cell")
    if row.get("backend") != plan["backend"]:
        raise ValueError("mixed backend evidence")
    return row


class CampaignRunner:
    """One coordinator with bounded async cells and crash-safe SQLite resume.

    Every execution gets a new attempt directory. Infra failures and failed
    outcomes are retained; resume only reuses a receipt after verifying all of
    its artifacts. An exclusive process lock prevents duplicate coordinators.
    """
    def __init__(self, output: str | Path, cells: Iterable[Mapping[str, Any]], *,
                 frozen: Mapping[str, Any], backend: str = "robotwin2", resume=False):
        self.output = Path(output).resolve()
        self.cells = [copy.deepcopy(dict(c)) for c in cells]
        if not self.cells or len({c["cell_id"] for c in self.cells}) != len(self.cells):
            raise ValueError("campaign requires nonempty unique cells")
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / "campaign.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock.close()
            raise RuntimeError("another coordinator owns this campaign") from None
        self.backend = backend
        self.frozen = copy.deepcopy(dict(frozen))
        plan = {"schema": "fede.matrix.v1", "backend": backend, "artifact_policy": POLICY,
                "frozen": dict(frozen), "cells": self.cells}
        plan_path = self.output / "plan.json"
        try:
            previous = json.loads(plan_path.read_text()) if plan_path.exists() else None
            # Old plans remain frozen; new receipts on their resume are sealed,
            # while existing receipts continue to advertise legacy storage.
            if previous is not None and "artifact_policy" not in previous:
                plan.pop("artifact_policy")
            self.require_finalization = plan.get("artifact_policy") == POLICY
            self.plan_hash = fingerprint(plan)
            plan["sha256"] = self.plan_hash
            if plan_path.exists():
                if not resume:
                    raise FileExistsError("campaign exists; pass resume to continue")
                if previous != plan:
                    raise ValueError("frozen campaign changed; start a new output directory")
            else:
                write_json(plan_path, plan)
            self.db = sqlite3.connect(self.output / "campaign.sqlite")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("CREATE TABLE IF NOT EXISTS cells "
                            "(cell_id TEXT PRIMARY KEY, state TEXT, attempts INTEGER, receipt TEXT)")
            for cell in self.cells:
                self.db.execute("INSERT OR IGNORE INTO cells VALUES (?, 'queued', 0, NULL)",
                                (cell["cell_id"],))
            # Process lock proves no surviving owner can still complete these jobs.
            self.db.execute("UPDATE cells SET state='queued' WHERE state='running'")
            self.db.commit()
        except BaseException:
            self.lock.close()
            raise

    def close(self):
        self.db.close()
        self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _journal(self, value):
        with (self.output / "journal.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _load_receipt(self, relative):
        return _read_receipt(self.output, relative, plan_hash=self.plan_hash,
                             require_finalization=getattr(self, "require_finalization", True))

    def rows(self):
        return [self._load_receipt(row[0]) for row in self.db.execute(
            "SELECT receipt FROM cells WHERE receipt IS NOT NULL ORDER BY cell_id")]

    async def run(self, execute_cell: Callable, *, concurrency=1, limit=None,
                  retry_infra=False, retry_filter=None) -> dict[str, Any]:
        if concurrency < 1 or (limit is not None and limit < 0):
            raise ValueError("invalid concurrency/limit")
        semaphore = asyncio.Semaphore(concurrency)
        selected = []
        for cell in self.cells:
            state, _, receipt = self.db.execute(
                "SELECT state, attempts, receipt FROM cells WHERE cell_id=?",
                (cell["cell_id"],)).fetchone()
            if receipt:
                previous = self._load_receipt(receipt)
                retryable = (retry_filter(previous) if retry_filter is not None else
                             previous["status"] == "infra_error" or previous.get("execution_complete") is False)
                if not (retry_infra and retryable):
                    continue
            if state != "done" or retry_infra:
                selected.append(cell)
        selected.sort(key=lambda c: c["group"] != "E0")
        if limit is not None:
            selected = selected[:limit]

        async def execute(cell):
            async with semaphore:
                cid = cell["cell_id"]
                number = self.db.execute("SELECT attempts FROM cells WHERE cell_id=?", (cid,)).fetchone()[0] + 1
                directory = self.output / "cells" / cid.split(":")[-1] / f"attempt-{number:04d}"
                directory.mkdir(parents=True, exist_ok=False)
                self.db.execute("UPDATE cells SET state='running', attempts=? WHERE cell_id=?",
                                (number, cid))
                self.db.commit()
                started = time.time()
                self._journal({"event": "started", "cell_id": cid, "attempt": number,
                               "time": started})
                try:
                    result = dict(await execute_cell(copy.deepcopy(cell), directory))
                    if result.get("backend") != self.backend:
                        raise ValueError("backend evidence mismatch; native and fake cannot be mixed")
                    if result.get("status") == "valid":
                        nonexecuted = validate_nonexecuted_failure(result, episode=True)
                        if not isinstance(result.get("verdict"), dict):
                            raise ValueError("valid row is missing the replay verdict")
                        state_verified = (result.get("replay_digest_match") is True
                                          or result.get("replay_state_match") is True)
                        if self.backend == "robotwin2" and not nonexecuted and not (
                                state_verified and result.get("replay_verdict_match") is True):
                            raise ValueError("valid native row requires fresh replay state/verdict")
                    result.setdefault("status", "infra_error")
                except Exception as exc:  # noqa: BLE001 - persist failed cells, then continue
                    result = {"backend": self.backend, "status": "infra_error",
                              "error": f"{type(exc).__name__}: {exc}"}
                row = {**result, **{k: v for k, v in cell.items() if k != "options"},
                       "wall_seconds": time.time() - started}
                if row["status"] == "valid" and "result" not in row and "outcome" in row:
                    row["result"] = row["outcome"]
                if row["status"] == "valid" and "result" not in row:
                    success = row.get("success", row["verdict"].get("hb_strict") == "success")
                    row["result"] = ("first_success" if row.get("initial_success", success)
                                     else "episode_recovery_success" if success else "complete_fail")
                artifacts = {str(p.relative_to(self.output)): _artifact_hash(p)
                             for p in sorted(directory.rglob("*")) if p.is_file()}
                finalization, additional = finalize_cell(self.output, directory, cell_id=cid,
                    attempt=number, plan_sha256=self.plan_hash, artifacts=artifacts)
                artifacts.update(additional)
                receipt = {"schema": "fede.matrix.receipt.v1", "plan_sha256": self.plan_hash,
                           "row": row, "artifacts": artifacts, "finalization": finalization}
                receipt["sha256"] = fingerprint(receipt)
                path = directory / "receipt.json"
                write_json(path, receipt)
                self.db.execute("UPDATE cells SET state='done', receipt=? WHERE cell_id=?",
                                (str(path.relative_to(self.output)), cid))
                self.db.commit()
                self._journal({"event": "completed", "cell_id": cid, "attempt": number,
                               "receipt_sha256": receipt["sha256"], "status": row["status"]})

        # Calibrate all selected expert items before generated groups start.
        for phase in (True, False):
            await asyncio.gather(*(execute(c) for c in selected if (c["group"] == "E0") == phase))
        rows = self.rows()
        report = summarise_matrix(rows)
        if self.frozen.get("split"):
            report["split_taxonomy"] = split_taxonomy(self.frozen["split"])
        report.update({"plan_sha256": self.plan_hash, "backend": self.backend,
                       "artifact_policy": POLICY if self.require_finalization else "legacy_plan",
                       "expected_cells": len(self.cells), "recorded_cells": len(rows),
                       "pending_cells": len(self.cells) - len(rows),
                       "terminal_exclusions": sum(not evaluated_policy(r) and completed_observation(r)
                                                  for r in rows),
                       "policy_budget_stops": sum(r.get("status") == "budget_exhausted" for r in rows),
                       "execution_incomplete_cells": sum(r.get("execution_complete") is False for r in rows),
                       "status": "complete" if len(rows) == len(self.cells) and all(
                           completed_observation(r) for r in rows) else "partial"})
        write_json(self.output / "report.json", report)
        return report


def _outcome(row):
    result = row.get("result", row.get("outcome"))
    if result not in SUCCESS_OUTCOMES | {"complete_fail", "correction_still_fail"}:
        raise ValueError("valid row is missing a valid outcome")
    return result


def _key(row):
    return row["task"], row["seed"], row["embodiment"]


def _cost(row):
    from fede.usage import logical_tokens

    value = row.get("cost", {})
    if isinstance(value, (int, float)):
        return float(value)
    input_tokens, output_tokens = logical_tokens(value, row)
    return (input_tokens + 4 * output_tokens
            + 2000 * float(value.get("sim_seconds", row.get("sim_seconds", 0))))


def summarise_matrix(rows: Iterable[Mapping[str, Any]], *, bootstrap_samples=10000,
                     seed=0) -> dict[str, Any]:
    rows = list(rows)
    experts = {_key(r): r for r in rows if r["group"] == "E0" and not r.get("injection_mode")}
    grouped = defaultdict(list)
    exclusions = defaultdict(lambda: defaultdict(int))
    seen = set()
    for row in rows:
        group = ("injection:" + row["injection_mode"] if row.get("injection_mode") else
                 row["group"] + (":" + row["ablation"] if row.get("ablation") else ""))
        label = f"{row.get('split', 'unknown')}/{group}"
        key = (label, row["item_id"])
        if key in seen:
            raise ValueError(f"duplicate matrix observation: {key}")
        seen.add(key)
        if not evaluated_policy(row):
            exclusions[label][row.get("status", "missing_status")] += 1
            continue
        validate_nonexecuted_failure(row, episode=True)
        expert = experts.get(_key(row))
        expert_valid = (expert is not None and expert.get("status") == "valid"
                        and expert.get("verdict", {}).get("hb_strict") == "success")
        if row["group"] != "E0" and not expert_valid:
            exclusions[label]["expert_unsolved" if expert else "expert_not_calibrated"] += 1
            continue
        _outcome(row)
        grouped[label].append(row)
    summaries = {}
    for label in sorted(set(grouped) | set(exclusions)):
        observations = grouped[label]
        metrics = {}
        extractors = {
            "initial_success_rate": lambda r: float(r.get("initial_success", _outcome(r) == "first_success")),
            "ultimate_success_rate": lambda r: float(_outcome(r) in SUCCESS_OUTCOMES),
            "complete_fail_rate": lambda r: float(_outcome(r) not in SUCCESS_OUTCOMES),
            "cost": _cost,
            "replay_digest_rate": lambda r: float(r.get("replay_digest_match") is True),
            "replay_state_equivalence_rate": lambda r: float(r.get("replay_digest_match") is True
                                                             or r.get("replay_state_match") is True),
            "replay_verdict_rate": lambda r: float(r.get("replay_verdict_match") is True),
        }
        for name, extract in extractors.items():
            values = defaultdict(list)
            eligible = ([r for r in observations if r.get("executed") is not False]
                        if name.startswith("replay_") else observations)
            for row in eligible:
                values[row["task"]].append(extract(row))
            metrics[name] = cluster_bootstrap(values, samples=bootstrap_samples, seed=seed)
            metrics[name]["n"] = len(eligible)
            metrics[name]["micro"] = (sum(extract(r) for r in eligible) / len(eligible)
                                       if eligible else None)
        summaries[label] = {"n": len(observations), "excluded": dict(exclusions[label]),
                            "metrics": metrics}
    comparisons = {}
    for split in sorted({r.get("split", "unknown") for r in rows}):
        left = {r["item_id"]: r for r in grouped[f"{split}/A_k"]}
        right = {r["item_id"]: r for r in grouped[f"{split}/D"]}
        keys = sorted(left.keys() & right.keys())
        comparison = {"n": len(keys), "unpaired_left": len(left) - len(keys),
                      "unpaired_right": len(right) - len(keys)}
        for name, extract in {
            "ultimate_success_rate": lambda r: float(_outcome(r) in SUCCESS_OUTCOMES),
            "complete_fail_rate": lambda r: float(_outcome(r) not in SUCCESS_OUTCOMES),
            "cost": _cost,
        }.items():
            pairs = defaultdict(list)
            for key in keys:
                pairs[left[key]["task"]].append((extract(left[key]), extract(right[key])))
            comparison[name] = paired_cluster_bootstrap(pairs, samples=bootstrap_samples, seed=seed)
        comparison["mcnemar"] = mcnemar_exact(
            [_outcome(left[k]) in SUCCESS_OUTCOMES for k in keys],
            [_outcome(right[k]) in SUCCESS_OUTCOMES for k in keys])
        comparisons[split] = comparison
    beyond_expert = [r["cell_id"] for r in rows if r["group"] != "E0"
                     and r.get("status") == "valid" and _outcome(r) in SUCCESS_OUTCOMES
                     and _key(r) in experts
                     and experts[_key(r)].get("status") == "valid"
                     and experts[_key(r)].get("verdict", {}).get("hb_strict") != "success"]
    from .metrics import pass_at_k
    pass_estimates = {}
    for label, observations in grouped.items():
        if not label.endswith("/A"):
            continue
        sample_groups = defaultdict(list)
        for row in observations:
            sample_groups[_key(row)].append(row)
        for k in (1, 3, 5):
            by_task = defaultdict(list)
            for (task, _, _), values in sample_groups.items():
                if len(values) >= k:
                    by_task[task].append(pass_at_k(len(values), sum(
                        _outcome(r) in SUCCESS_OUTCOMES for r in values), k))
            pass_estimates[f"{label}/pass@{k}"] = cluster_bootstrap(
                by_task, samples=bootstrap_samples, seed=seed)
    return {"schema": "fede.matrix.report.v1", "groups": summaries,
            "pass_at_k": pass_estimates,
            "D_minus_A_k": comparisons, "beyond_expert": beyond_expert,
            "denominator": "E0-solvable evaluated items, including static code rejection and policy budget failures; "
                           "replay metrics use executed items only; task-macro headline"}
