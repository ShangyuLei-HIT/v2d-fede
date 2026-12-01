"""Persistent RSI rounds over fresh simulator executions and sealed releases.

Inspired by ASPIRE's candidate-by-seed identity checks and sealed validation
artifacts. Stored summaries are never a substitute for executing a candidate.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
from collections.abc import Mapping
from pathlib import Path

from fede.evaluation.campaign import evaluated_policy

from .cluster import cluster_attempts
from .controller import Patch, RSIController, _hash
from .ledger import TestLedger


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _evidence_inventory(root):
    """Snapshot immutable round evidence, including retry history and native receipts."""
    result, digests = {}, {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.name.endswith((".lock", "-wal", "-shm")):
            continue
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino)
        if key not in digests:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            digests[key] = "sha256:" + digest.hexdigest()
        result[str(path.relative_to(root))] = digests[key]
    return result


async def _call(function, *args):
    value = function(*args)
    return await value if inspect.isawaitable(value) else value


def _seed_range(split, partition):
    bounds = split["seed_ranges"][partition]
    return int(bounds[0]), int(bounds[1])


def validate_items(items, split, partition):
    tasks = split["splits"]["train" if partition == "seen_dev" else partition]
    low, high = _seed_range(split, partition)
    ids = set()
    for item in items:
        if item["task"] not in tasks or not low <= int(item["seed"]) < high:
            raise ValueError(f"item outside frozen {partition} split")
        if not item.get("item_id") or item["item_id"] in ids:
            raise ValueError("items require unique item_id")
        ids.add(item["item_id"])
    return ids


def make_items(split, partition="dev", *, seed_count=20, embodiments=None):
    low, high = _seed_range(split, partition)
    if seed_count < 1 or low + seed_count > high:
        raise ValueError("requested seed count outside frozen interval")
    result = []
    tasks = split["splits"]["train" if partition == "seen_dev" else partition]
    for task in tasks:
        for seed in range(low, low + seed_count):
            for embodiment in embodiments or split.get("embodiments", ["aloha-agilex", "franka-panda"]):
                result.append({"item_id": f"{task}:{seed}:{embodiment}:0", "task": task,
                               "seed": seed, "embodiment": embodiment, "sample_idx": 0,
                               "family": split.get("families", {}).get(task, "unknown"),
                               "split": partition})
    return result


class RSICampaign:
    def __init__(self, output_dir, spec, split, grader_hash, dev_items):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.split, self.dev_items = copy.deepcopy(split), copy.deepcopy(list(dev_items))
        validate_items(self.dev_items, self.split, "dev")
        self.controller = RSIController(spec, grader_hash=grader_hash, split_hash=_hash(split),
                                        test_tasks=split["splits"]["test"])
        self.identity = {"split_hash": _hash(split), "grader_hash": grader_hash,
                         "initial_spec_hash": _hash(spec), "dev_items_hash": _hash(self.dev_items)}
        self.train_rows = []
        self.invariant_check = lambda: None
        self.round_index = 0
        self.round_receipts = []
        self.promotions_since_release = 0
        self.previous_release_spec = copy.deepcopy(spec)
        state_path = self.output_dir / "state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            expected_state_hash = state.pop("state_hash", None)
            if expected_state_hash != _hash(state):
                raise ValueError("RSI persisted state integrity mismatch")
            if state["identity"] != self.identity:
                raise ValueError("RSI resume identity differs from sealed campaign")
            self.controller.spec = state["spec"]
            self.controller.tabu = state["tabu"]
            self.round_index = state["round_index"]
            self.promotions_since_release = state["promotions_since_release"]
            self.previous_release_spec = state["previous_release_spec"]
            self.train_rows = state.get("train_rows", [])
            self.round_receipts = state.get("round_receipts", [])
            self.completed_rounds()
        else:
            _write(self.output_dir / "frozen.json", {**self.identity, "split": split,
                                                   "dev_items": self.dev_items, "spec": spec})
            self._save()

    def _save(self):
        state = {
            "schema": "fede.rsi.state.v1", "identity": self.identity,
            "spec": self.controller.spec, "tabu": self.controller.tabu,
            "round_index": self.round_index,
            "round_receipts": self.round_receipts,
            "promotions_since_release": self.promotions_since_release,
            "previous_release_spec": self.previous_release_spec,
            "train_rows": self.train_rows,
        }
        _write(self.output_dir / "state.json", {**state, "state_hash": _hash(state)})

    def completed_rounds(self):
        """Load all completed decisions only after verifying their sealed artifacts."""
        if len(self.round_receipts) != self.round_index:
            raise ValueError("RSI completed round receipt index is missing or inconsistent")
        decisions = []
        for index, entry in enumerate(self.round_receipts, 1):
            directory = self.output_dir / f"round-{index:04d}"
            if _evidence_inventory(directory) != entry["artifacts"]:
                raise ValueError("completed RSI round evidence changed")
            path = (self.output_dir / entry["decision_path"]).resolve()
            if not path.is_relative_to(directory.resolve()):
                raise ValueError("unsafe RSI round receipt path")
            decision = json.loads(path.read_text())
            if decision["round"] != index or _hash(decision) != entry["decision_hash"]:
                raise ValueError("completed RSI round decision changed")
            decisions.append(decision)
        return decisions

    def add_train_evidence(self, rows):
        rows = copy.deepcopy(list(rows))
        for row in rows:
            if row.get("split") != "train":
                raise ValueError("proposer evidence must be explicitly train-labelled")
            low, high = _seed_range(self.split, "train")
            if row.get("task") not in self.split["splits"]["train"] or not low <= row["seed"] < high:
                raise ValueError("train evidence violates frozen task/seed split")
        existing = {row["attempt_id"]: row for row in self.train_rows}
        for row in rows:
            if row["attempt_id"] in existing:
                if _hash(row) != _hash(existing[row["attempt_id"]]):
                    raise ValueError("train evidence changed for an existing attempt identity")
            else:
                self.train_rows.append(row)
                existing[row["attempt_id"]] = row
        self._save()

    def proposal_context(self):
        clusters = cluster_attempts(self.train_rows, include_observations=True)
        by_id = {row["attempt_id"]: row for row in self.train_rows}
        examples = []
        for cluster in clusters:
            failed, recovered = 0, 0
            for aid in cluster.attempt_ids:
                row = by_id[aid]
                success = row.get("outcome") == "episode_recovery_success"
                if success and recovered >= 2 or not success and failed >= 4:
                    continue
                example = {k: copy.deepcopy(row[k]) for k in
                                 ("attempt_id", "task", "failure", "source", "f0", "f2", "image")
                                 if k in row}
                if isinstance(example.get("failure"), dict):
                    example["failure"] = {k: v for k, v in example["failure"].items() if k in {
                        "type", "stage", "api", "block_id", "observability", "recoverable",
                        "first_detected_tick"}}
                examples.append(example)
                recovered += int(success)
                failed += int(not success)
        return {"clusters": [c.as_dict() for c in clusters], "examples": examples,
                "spec": copy.deepcopy(self.controller.spec),
                "tabu": copy.deepcopy(self.controller.tabu)}

    async def run_round(self, propose, evaluate):
        self.invariant_check()
        index = self.round_index + 1
        context = self.proposal_context()
        root_directory = self.output_dir / f"round-{index:04d}"
        directory = root_directory
        proposal_source = None
        retry_of = None
        if root_directory.exists():
            previous = [root_directory, *sorted((root_directory / "retries").glob("retry-*"))]
            for prior in previous:
                context_path = prior / "train_context.json"
                if context_path.exists() and _hash(json.loads(context_path.read_text())) != _hash(context):
                    raise ValueError("interrupted round context changed; retry requires frozen train evidence and generator")
                if (prior / "proposals.json").exists():
                    proposal_source = prior / "proposals.json"
            retries = root_directory / "retries"
            retries.mkdir(exist_ok=True)
            directory = retries / f"retry-{len(previous):04d}"
            retry_of = str(previous[-1].relative_to(self.output_dir))
        directory.mkdir()
        evaluation_directory = (root_directory if getattr(evaluate, "supports_item_resume", False)
                                else directory)
        _write(directory / "train_context.json", context)
        preregistered = {"min_dev_items": 240, "min_gain_pp": 3, "max_family_regression_pp": 5,
                         "max_cost_ratio": 1.25, "cost_weights": [1, 4, 2000],
                         "bootstrap_samples": 10000, "bootstrap_seed": 0,
                         **self.identity, "candidate_budget": self.controller.spec.get("budget", {}),
                         "context_hash": _hash(context)}
        _write(directory / "preregistered.json", preregistered)
        baseline_spec = copy.deepcopy(self.controller.spec)
        receipt = {"schema": "fede.rsi.decision.v2", "round": index, "status": "running",
                   "decisions": [], "selected_patch_id": None, "preregistered": preregistered,
                   "native_evaluation": False, "retry_of": retry_of,
                   "retry_policy": (("verified_item_resume" if evaluation_directory == root_directory
                                      else "frozen_proposals_fresh_evaluation") if retry_of else None)}
        _write(directory / "decision.json", receipt)
        before_controller = copy.deepcopy(self.controller)
        before_promotions = self.promotions_since_release
        try:
            if proposal_source:
                proposals = json.loads(proposal_source.read_text())
                expected_hash = proposals.pop("proposals_hash", None)
                if expected_hash is not None and expected_hash != _hash(proposals):
                    raise ValueError("interrupted round proposal integrity mismatch")
                patches = [Patch(row["patch_id"], tuple(row["cluster_key"]), row["fields"],
                                 tuple(row.get("evidence_attempt_ids", [])), row.get("expected_effect", ""))
                           for row in proposals["patches"]]
                receipt["proposal_source"] = str(proposal_source.relative_to(self.output_dir))
                receipt["proposal_source_hash"] = _hash(proposals)
            else:
                patches = await _call(propose, context)
                proposals = {"patches": [p.as_dict() for p in patches],
                             "provider_response": getattr(propose, "last_response", None)}
            _write(directory / "proposals.json", {**proposals, "proposals_hash": _hash(proposals)})
            if len(patches) > 4 or len({p.patch_id for p in patches}) != len(patches):
                raise ValueError("round requires at most four uniquely identified patches")
            baseline = None
            native_checks = []
            accepted = []
            for patch in patches:
                if not isinstance(patch, Patch) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", patch.patch_id):
                    raise ValueError("invalid patch identity")
                errors = self.controller.validate(patch)
                if "exemplars" in patch.fields:
                    trusted = {row["attempt_id"]: row for row in self.train_rows}
                    examples = patch.fields["exemplars"]
                    if not isinstance(examples, list):
                        errors.append("exemplars must reference verified train evidence")
                    else:
                        resolved = []
                        for example in examples:
                            evidence = trusted.get(example.get("attempt_id")) if isinstance(example, dict) else None
                            if (not evidence or evidence.get("split") != "train"
                                    or evidence.get("origin") == "expert"
                                    or evidence.get("replay", {}).get("digest_match") is not True
                                    or evidence.get("replay", {}).get("verdict_match") is not True):
                                errors.append("exemplar has no trusted replay-valid train evidence")
                            elif example.get("source", evidence.get("source")) != evidence.get("source"):
                                errors.append("exemplar program differs from immutable train evidence")
                            else:
                                resolved.append({key: evidence[key] for key in
                                                 ("attempt_id", "split", "source", "replay")
                                                 if key in evidence})
                        if not errors:
                            patch = Patch(patch.patch_id, patch.cluster_key,
                                          {**patch.fields, "exemplars": resolved},
                                          patch.evidence_attempt_ids, patch.expected_effect)
                if "curriculum" in patch.fields:
                    weights = patch.fields["curriculum"]
                    if (not isinstance(weights, dict) or not weights
                            or set(weights) - set(self.split["splits"]["train"])
                            or any(not isinstance(v, (int, float)) or not 0 < v <= 1
                                   for v in weights.values())):
                        errors.append("curriculum must map train tasks to positive weights <= 1")
                    if int(self.controller.spec.get("train_items_per_round", 0)) <= 0:
                        errors.append("curriculum requires a positive train collection budget")
                cluster = next((c for c in context["clusters"] if tuple(c["key"]) == patch.cluster_key), None)
                if (cluster is None or not cluster["eligible"] or not patch.evidence_attempt_ids
                        or not set(patch.evidence_attempt_ids) <= set(cluster["attempt_ids"])):
                    errors.append("patch is not supported by one eligible train cluster")
                if errors:
                    rejection = {"patch_id": patch.patch_id, "accepted": False,
                                 "reason": "; ".join(errors), "fields_hash": _hash(patch.fields)}
                    self.controller.tabu.append(rejection)
                    receipt["decisions"].append(rejection)
                    continue
                candidate = self.controller.apply(patch)
                if baseline is None:
                    baseline = await _call(evaluate, baseline_spec, self.dev_items, evaluation_directory / "keep_current")
                    self._check_rows(baseline, self.dev_items)
                    native_checks.append(all(r.get("backend") in {"robotwin", "robotwin2"}
                                             and r.get("provider") not in {None, "fake"}
                                             and r.get("execution_complete") is not False
                                             for r in baseline))
                    _write(directory / "keep_current.json", baseline)
                rows = await _call(evaluate, candidate, self.dev_items, evaluation_directory / patch.patch_id)
                self.invariant_check()
                self._check_rows(rows, self.dev_items)
                native_checks.append(all(r.get("backend") in {"robotwin", "robotwin2"}
                                         and r.get("provider") not in {None, "fake"}
                                         and r.get("execution_complete") is not False for r in rows))
                _write(directory / f"{patch.patch_id}.json", {"spec": candidate, "rows": rows,
                                                           "rows_hash": _hash(rows)})
                decision = self.controller.evaluate(
                    patch, keep_current=baseline_spec,
                    evaluate=lambda spec, before=baseline, after=rows: {
                        "rows": before if _hash(spec) == _hash(baseline_spec) else after})
                receipt["decisions"].append(decision.as_dict())
                if decision.accepted:
                    accepted.append(decision)
            if accepted:
                winner = max(accepted, key=lambda d: (d.delta_ultimate, -d.cost_ratio, d.patch_id))
                self.controller.release(winner)
                self.promotions_since_release += 1
                receipt["selected_patch_id"] = winner.patch_id
            receipt["status"] = "completed" if patches else "no_eligible_proposal"
            receipt["native_evaluation"] = bool(native_checks) and all(native_checks)
            receipt["generator_hash"] = _hash(self.controller.spec)
            receipt["no_promotion_reason"] = None if accepted else (
                "no candidate cleared the preregistered paired dev gate" if patches
                else "no eligible train proposal; this is not evidence of completed RSI evaluation")
            self.round_index = index
        except BaseException as exc:
            self.controller = before_controller
            self.promotions_since_release = before_promotions
            receipt["status"] = "error" if isinstance(exc, Exception) else "interrupted"
            receipt["error_type"] = type(exc).__name__
            _write(directory / "decision.json", receipt)
            raise
        _write(directory / "decision.json", receipt)
        self.round_receipts.append({"decision_path": str((directory / "decision.json").relative_to(self.output_dir)),
                                    "decision_hash": _hash(receipt),
                                    "artifacts": _evidence_inventory(root_directory)})
        self._save()
        return receipt

    @staticmethod
    def _check_rows(rows, items):
        actual, expected = [r.get("item_id") for r in rows], [r["item_id"] for r in items]
        if len(actual) != len(set(actual)) or set(actual) != set(expected):
            raise ValueError("evaluation did not return exactly the sealed item cohort")
        indexed = {item["item_id"]: item for item in items}
        for row in rows:
            item = indexed[row["item_id"]]
            if any(key in item and row.get(key) != item[key] for key in
                   ("task", "seed", "embodiment", "sample_idx", "family", "split")):
                raise ValueError("evaluation row identity differs from the sealed cohort")

    async def release(self, evaluate, test_items, *, campaign_end=False):
        self.invariant_check()
        if self.promotions_since_release < 2 and not campaign_end:
            raise ValueError("sealed test requires two promotions or campaign end")
        validate_items(test_items, self.split, "test")
        root_directory = self.output_dir / "releases" / f"release-{self.round_index:04d}"
        request_path = root_directory / "request.json"
        request = {"identity": self.identity, "round": self.round_index,
                   "test_items_hash": _hash(test_items), "dev_items_hash": _hash(self.dev_items),
                   "spec": copy.deepcopy(self.controller.spec),
                   "previous_release_spec": copy.deepcopy(self.previous_release_spec)}
        directory, retry_of = root_directory, None
        if request_path.exists():
            sealed = json.loads(request_path.read_text())
            expected = sealed.pop("request_hash", None)
            if expected != _hash(sealed):
                raise ValueError("release request integrity mismatch")
            if any(sealed[key] != request[key] for key in
                   ("identity", "round", "test_items_hash", "dev_items_hash")):
                raise ValueError("release resume identity changed")
            permitted = [_hash(sealed["spec"])]
            recorded_freezes = {row.get("metadata", {}).get("frozen_hash") for row in
                               TestLedger(self.output_dir / "ledger/test_access.jsonl").rows()}
            for frozen_path in [root_directory / "frozen.json", *sorted(
                    (root_directory / "retries").glob("retry-*/frozen.json"))]:
                if frozen_path.exists():
                    prior_frozen = json.loads(frozen_path.read_text())
                    if _hash(prior_frozen) in recorded_freezes:
                        permitted.append(_hash(prior_frozen["spec"]))
            if _hash(self.controller.spec) not in permitted:
                raise ValueError("release generator changed after test freeze")
            request = sealed
            retries = root_directory / "retries"
            retries.mkdir(exist_ok=True)
            previous = sorted(retries.glob("retry-*"))
            directory = retries / f"retry-{len(previous) + 1:04d}"
            retry_of = str((previous[-1] if previous else root_directory).relative_to(self.output_dir))
        elif root_directory.exists() and any(root_directory.iterdir()):
            raise ValueError("legacy release without a sealed request cannot be resumed safely")
        directory.mkdir(parents=True, exist_ok=directory == root_directory)
        if not request_path.exists():
            _write(request_path, {**request, "request_hash": _hash(request)})
        evaluation_directory = (root_directory if getattr(evaluate, "supports_item_resume", False)
                                else directory)
        # Attribution and retirement use dev only, before opening sealed test.
        crossed = {}
        old, new = request["previous_release_spec"], copy.deepcopy(request["spec"])
        for prompt_name, prompt_spec in (("old", old), ("new", new)):
            for lesson_name, lesson_spec in (("old", old), ("new", new)):
                spec = copy.deepcopy(new)
                for key in ("system_contract", "capability_manifest", "embodiment_card"):
                    if key in prompt_spec:
                        spec[key] = copy.deepcopy(prompt_spec[key])
                    else:
                        spec.pop(key, None)
                spec["lessons"] = copy.deepcopy(lesson_spec.get("lessons", []))
                label = f"{prompt_name}_prompt_{lesson_name}_lessons"
                crossed[label] = await _call(evaluate, spec, self.dev_items, evaluation_directory / label)
                self._check_rows(crossed[label], self.dev_items)
        _write(directory / "crossed_dev.json", crossed)
        base_rows = crossed["new_prompt_new_lessons"]
        retirement = []
        for index, lesson in enumerate(list(new.get("lessons", []))):
            ablated = copy.deepcopy(new)
            ablated["lessons"].remove(lesson)
            result = await _call(evaluate, ablated, self.dev_items,
                                 evaluation_directory / f"leave-one-out-{index:03d}")
            self._check_rows(result, self.dev_items)
            a, b = {r["item_id"]: r for r in base_rows}, {r["item_id"]: r for r in result}
            pairs = [(a[k], b[k]) for k in a if a[k].get("expert_valid") is True
                     and b[k].get("expert_valid") is True and evaluated_policy(a[k])
                     and evaluated_policy(b[k])
                     and a[k].get("execution_complete") is not False
                     and b[k].get("execution_complete") is not False]
            success = {"first_success", "episode_recovery_success"}
            gain = (sum(int(x.get("outcome") in success) - int(y.get("outcome") in success)
                        for x, y in pairs) / len(pairs)) if pairs else None
            retire = len(pairs) >= 240 and gain <= 0
            retirement.append({"lesson": lesson, "paired_items": len(pairs),
                               "gain": gain, "retired": retire, "rows_hash": _hash(result)})
            _write(directory / f"leave-one-out-{index:03d}.json", result)
            if retire:
                new, base_rows = ablated, result
        _write(directory / "lesson_retirement.json", retirement)
        new["generator_version"] = _hash({k: v for k, v in new.items() if k != "generator_version"})
        frozen = {"spec": new, "split": self.split, "grader_hash": self.controller.grader_hash}
        before_hash = _hash(frozen)
        _write(directory / "frozen.json", frozen)
        ledger = TestLedger(self.output_dir / "ledger" / "test_access.jsonl")
        rows = None
        try:
            ledger.record(generator_hash=_hash(new), item_count=len(test_items),
                          result_hash="pending", metadata={"phase": "started", "frozen_hash": before_hash,
                              "release_attempt": str(directory.relative_to(self.output_dir)), "retry_of": retry_of})
            rows = await _call(evaluate, copy.deepcopy(new), list(test_items), evaluation_directory / "test")
            self.invariant_check()
            self._check_rows(rows, test_items)
            if _hash(frozen) != before_hash:
                raise ValueError("release specification changed during sealed test")
            _write(directory / "test.json", rows)
            self.controller.spec = new
            self.promotions_since_release = 0
            self.previous_release_spec = copy.deepcopy(new)
            self._save()
            receipt = {"schema": "fede.rsi.release.v1", "frozen_hash": before_hash,
                       "status": "completed" if all(evaluated_policy(r)
                           and r.get("execution_complete") is not False for r in rows) else "partial",
                       "generator_hash": _hash(new), "result_hash": _hash(rows),
                       "test_items": len(test_items), "crossed_groups": list(crossed), "retry_of": retry_of,
                       "evaluation_directory": str(evaluation_directory.relative_to(self.output_dir))}
            _write(directory / "release.json", receipt)
            return receipt
        finally:
            ledger.record(generator_hash=_hash(new), item_count=len(test_items),
                          result_hash=_hash(rows) if rows is not None else "error",
                          metadata={"phase": "finished", "frozen_hash": before_hash,
                                    "release_attempt": str(directory.relative_to(self.output_dir)), "retry_of": retry_of,
                                    "freeze_match": _hash(frozen) == before_hash})


def native_evaluator(executor):
    """Evaluate sealed E0+D subcampaigns with item-level, artifact-checked resume."""
    from fede.evaluation.campaign import CampaignRunner, group_options, read_receipt

    expert_rows = {}
    backend_config = getattr(executor, "backend", {})
    backend_name = backend_config.get("name", "fake") if isinstance(backend_config, Mapping) else "fake"
    backend = "robotwin2" if backend_name in {"robotwin", "robotwin2"} else "fake"
    executor_config = getattr(executor, "config", {})
    config_hash = _hash(executor_config)

    def check_origin(origin):
        """A cached E0 row retains the first verified receipt/artifact chain."""
        root = Path(origin["campaign"])
        plan = json.loads((root / "plan.json").read_text())
        if (plan["sha256"] != origin["plan_hash"]
                or _hash({key: value for key, value in plan.items() if key != "sha256"}) != origin["plan_hash"]):
            raise ValueError("cached expert campaign identity mismatch")
        row = read_receipt(root, origin["receipt"])
        if _hash(row) != origin["row_hash"]:
            raise ValueError("cached expert receipt changed")
        return row

    async def evaluate(spec: Mapping, items, output_dir):
        items = copy.deepcopy(list(items))
        if not items or len({item["item_id"] for item in items}) != len(items):
            raise ValueError("native evaluation requires nonempty unique items")
        cells, by_id, expert_cell_ids = [], {}, {}
        for index, original in enumerate(items):
            item = dict(original)
            if backend == "fake":
                # Test-only injected adapters remain explicitly fake, even
                # when their minimal fixture omits simulator identity fields.
                item = {"task": "fixture", "seed": index, "embodiment": "fixture",
                        "sample_idx": 0, "split": "dev", **item}
            by_id[item["item_id"]] = item
            for group in ("E0", "D"):
                cell = {**item, "group": group, "options": group_options(group,
                    attempt_budget=int(executor_config.get("recovery", {}).get("max_attempts_per_episode", 7)),
                    generator_spec=spec)}
                if group == "D":
                    cell["generator_config"] = copy.deepcopy(dict(spec))
                cell["cell_id"] = "rsi-" + _hash(cell)[7:39]
                if group == "E0":
                    expert_cell_ids[item["item_id"]] = cell["cell_id"]
                cells.append(cell)
        target = Path(output_dir) / "campaign"
        frozen = {"generator_spec": copy.deepcopy(dict(spec)), "items": items,
                  "executor_config_hash": config_hash}
        fatal = []
        with CampaignRunner(target, cells, frozen=frozen, backend=backend,
                            resume=(target / "plan.json").exists()) as runner:
            def load_expert(relative):
                row = runner._load_receipt(relative)
                origin = row.get("rsi_expert_origin") or {"campaign": str(runner.output),
                    "plan_hash": runner.plan_hash, "receipt": relative, "row_hash": _hash(row)}
                check_origin(origin)
                cached = (row, origin)
                expert_rows[_hash(by_id[row["item_id"]])] = cached
                return cached

            def import_experts():
                for (relative,) in runner.db.execute("SELECT receipt FROM cells WHERE receipt IS NOT NULL"):
                    row = runner._load_receipt(relative)
                    if row["group"] != "E0":
                        continue
                    load_expert(relative)
            import_experts()

            async def execute(cell, directory):
                key = _hash(by_id[cell["item_id"]])
                cached = expert_rows.get(key)
                if cell["group"] == "E0" and cached and cached[0].get("status") != "infra_error":
                    row, origin = cached
                    if origin is not None:
                        check_origin(origin)
                    return {**row, "rsi_expert_origin": origin, "reused_calibration": True}
                if cell["group"] == "D":
                    receipt = runner.db.execute("SELECT receipt FROM cells WHERE cell_id=?",
                        (expert_cell_ids[cell["item_id"]],)).fetchone()
                    cached = load_expert(receipt[0]) if receipt and receipt[0] else None
                    if not cached or cached[0].get("status") == "infra_error":
                        return {"backend": backend, "status": "infra_error", "execution_complete": False,
                                "reason": "expert calibration unavailable", "expert_valid": False}
                    cell["expert_valid"] = cached[0].get("status") == "valid" and cached[0].get("success") is True
                row = dict(await executor.execute_cell(cell, directory))
                if (cell["group"] == "D" and row.get("backend") in {"robotwin", "robotwin2"}
                        and row.get("generator_config_hash") != _hash(spec)):
                    fatal.append("native receipt generator configuration hash mismatch")
                    raise ValueError(fatal[-1])
                if backend == "fake" and "backend" not in row:
                    row["backend"] = "fake"
                    row.setdefault("verdict", {"hb_strict": "success" if row.get("success") else "fail"})
                if row.get("status") == "valid" and "outcome" not in row:
                    row["outcome"] = (("episode_recovery_success" if row.get("recovered") else "first_success")
                                      if row.get("success") else "complete_fail")
                if cell["group"] == "D":
                    row.update(expert_valid=cell["expert_valid"],
                               expert_result_hash=cached[1]["row_hash"] if cached[1] else _hash(cached[0]),
                               generator_spec_hash=_hash(spec))
                return row

            await runner.run(execute, retry_infra=True)
            if fatal:
                raise ValueError(fatal[0])
            import_experts()
            rows = {row["item_id"]: row for row in runner.rows() if row["group"] == "D"}
            for row in rows.values():
                if (row.get("backend") == "robotwin2" and evaluated_policy(row)
                        and row.get("generator_config_hash") != _hash(spec)):
                    raise ValueError("native receipt generator configuration hash mismatch")
                if row.get("status") == "infra_error" or row.get("execution_complete") is False:
                    raise RuntimeError("RSI evaluation incomplete; resume the sealed item campaign")
            return [rows[item["item_id"]] for item in items]
    evaluate.supports_item_resume = True
    return evaluate


async def run_campaign(config, output, split, train_rows, *, rounds=2, release=False,
                       executor=None, provider=None, spec=None, seed_count=20,
                       dry_run=False, propose_only=False, release_only=False):
    """Run provider-proposed rounds; native execution is never replaced by fixtures."""
    from fede.execution import NativeExecutor
    from fede.providers.factory import provider_from_config

    from .proposer import ProviderProposer

    config = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    if isinstance(split, (str, Path)):
        split = json.loads(Path(split).read_text())
    train_rows = [] if train_rows is None else train_rows
    if isinstance(train_rows, (str, Path)):
        path = Path(train_rows)
        if path.suffix == ".jsonl":
            train_rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            data = json.loads(path.read_text())
            train_rows = data.get("rows", data) if isinstance(data, dict) else data
    if rounds < 1:
        raise ValueError("RSI rounds must be positive")
    generation = config.get("generation", {})
    if not dry_run and provider is None and generation.get("provider", "fake") == "fake":
        raise ValueError("formal native RSI requires a configured real provider")
    spec = spec or {"model": generation.get("model", ""),
                    "sampler_params": {key: generation[key] for key in
                        ("temperature", "temperatures", "max_output_tokens") if key in generation},
                    "budget": config.get("budget", {}),
                    "train_items_per_round": config.get("rsi", {}).get("train_items_per_round", 0)}
    dev_items = make_items(split, seed_count=seed_count)
    if dry_run:
        return {"schema": "fede.rsi.plan.v1", "status": "planned",
                "rounds": rounds, "dev_items": len(dev_items),
                "dev_items_hash": _hash(dev_items), "split_hash": _hash(split),
                "spec_hash": _hash(spec), "release": release or release_only,
                "provider_calls": 0, "simulator_started": False}
    sources = frozen_sources(config, split)
    campaign = RSICampaign(output, spec, split, _hash(sources), dev_items)
    def check_sources():
        if frozen_sources(config, split) != sources:
            raise ValueError("frozen evaluator, runtime, or task predicate source changed")
    campaign.invariant_check = check_sources
    _write(Path(output) / "frozen_sources.json", sources)
    campaign.add_train_evidence(train_rows)
    own_provider, own_executor = provider is None, executor is None
    try:
        if not release_only:
            provider = provider or provider_from_config(config, output=Path(output) / "proposer")
            proposer = ProviderProposer(provider, model=generation.get("model", ""),
                                        test_tasks=split["splits"]["test"])
            if propose_only:
                context = campaign.proposal_context()
                patches = proposer(context)
                result = {"schema": "fede.rsi.proposals.v1", "status": "proposed",
                          "round": campaign.round_index + 1,
                          "patches": [p.as_dict() for p in patches], "context_hash": _hash(context)}
                target = Path(output) / f"proposals-{campaign.round_index + 1:04d}.json"
                if target.exists():
                    raise ValueError("proposal receipt already exists")
                _write(target, result)
                return result
        executor = executor or NativeExecutor(config, output=output)
        evaluator = native_evaluator(executor)
        receipts = campaign.completed_rounds()
        if not release_only:
            # --rounds is the sealed target total, not an increment on each retry.
            if campaign.round_index > rounds:
                raise ValueError("requested RSI total rounds is below the completed round count")
            while campaign.round_index < rounds:
                pending = campaign.output_dir / f"round-{campaign.round_index + 1:04d}"
                if campaign.controller.spec.get("curriculum") and not pending.exists():
                    await collect_train(campaign, executor)
                receipts.append(await campaign.run_round(proposer, evaluator))
        result = {"schema": "fede.rsi.campaign.v1", "rounds": receipts,
                  "generator_spec": campaign.controller.spec,
                  "native_evaluation_completed": bool(receipts) and all(
                      r.get("native_evaluation") and any(d.get("paired_items", 0) >= 240
                      for d in r["decisions"]) for r in receipts)}
        result["status"] = "completed" if result["native_evaluation_completed"] else "partial"
        if release or release_only:
            result["release"] = await campaign.release(
                evaluator, make_items(split, "test", seed_count=seed_count), campaign_end=True)
            if release_only or result["release"]["status"] == "partial":
                result["status"] = result["release"]["status"]
        _write(Path(output) / "summary.json", result)
        return result
    finally:
        if own_provider and provider is not None:
            provider.close()
        if own_executor and executor is not None and hasattr(executor, "close"):
            await _call(executor.close)


async def collect_train(campaign, executor):
    """Collect a sealed train allocation with item resume, never dev/test."""
    from fede.evaluation.campaign import CampaignRunner, group_options

    spec = campaign.controller.spec
    budget = int(spec.get("train_items_per_round", 0))
    if budget <= 0:
        raise ValueError("curriculum has no train collection budget")
    tasks = campaign.split["splits"]["train"]
    weights = {task: float(spec.get("curriculum", {}).get(task, 0.01)) for task in tasks}
    allocation_path = campaign.output_dir / "train" / f"allocation-{campaign.round_index + 1:04d}.json"
    if allocation_path.exists():
        allocation = json.loads(allocation_path.read_text())
        expected = allocation.pop("allocation_hash", None)
        if expected != _hash(allocation):
            raise ValueError("train allocation integrity mismatch")
        if allocation["generator_hash"] != _hash(spec) or allocation["identity"] != campaign.identity:
            raise ValueError("train allocation generator or split changed")
        cells = allocation["cells"]
    else:
        total = sum(weights.values())
        counts = {task: 0 for task in tasks}
        used = {(r["task"], r["seed"]) for r in campaign.train_rows}
        low, high = _seed_range(campaign.split, "train")
        cells = []
        for index in range(budget):
            task = max(tasks, key=lambda t: ((index + 1) * weights[t] / total - counts[t], t))
            counts[task] += 1
            seed = next((s for s in range(low, high) if (task, s) not in used), None)
            if seed is None:
                raise ValueError("train seed range exhausted")
            used.add((task, seed))
            embodiment = campaign.split.get("embodiments", ["aloha-agilex"])[index % len(
                campaign.split.get("embodiments", ["aloha-agilex"]))]
            cell = {"item_id": f"train:{task}:{seed}:{embodiment}", "task": task, "seed": seed,
                    "embodiment": embodiment, "split": "train", "sample_idx": 0, "group": "D",
                    "generator_config": copy.deepcopy(spec), "options": group_options("D", generator_spec=spec)}
            cell["cell_id"] = "rsi-train-" + _hash(cell)[7:31]
            cells.append(cell)
        allocation = {"weights": weights, "counts": counts, "items": budget, "cells": cells,
                      "identity": campaign.identity, "generator_hash": _hash(spec)}
        _write(allocation_path, {**allocation, "allocation_hash": _hash(allocation)})
    validate_items(cells, campaign.split, "train")
    backend = "robotwin2" if getattr(executor, "backend", {}).get("name") in {"robotwin", "robotwin2"} else "fake"
    target = campaign.output_dir / "train" / f"round-{campaign.round_index + 1:04d}"
    fatal = []
    async def execute(cell, directory):
        result = dict(await executor.execute_cell(cell, directory))
        if result.get("backend") in {"robotwin", "robotwin2"} and result.get("generator_config_hash") != _hash(spec):
            fatal.append("train receipt generator configuration hash mismatch")
            raise ValueError(fatal[-1])
        if backend == "fake" and "backend" not in result:
            result.update(backend="fake")
            result.setdefault("status", "valid")
            result.setdefault("verdict", {"hb_strict": "success" if result.get("success") else "fail"})
            result.setdefault("outcome", "first_success" if result.get("success") else "complete_fail")
        result["collection_attempt_dir"] = str(directory)
        return result
    with CampaignRunner(target, cells, frozen=allocation, backend=backend,
                        resume=(target / "plan.json").exists()) as runner:
        await runner.run(execute, retry_infra=True)
        rows = runner.rows()
        if fatal:
            raise ValueError(fatal[0])
        by_id = {cell["item_id"]: cell for cell in cells}
        evidence = []
        for result in rows:
            if result.get("status") != "valid" or result.get("execution_complete") is False:
                continue
            cell = by_id[result["item_id"]]
            for attempt_index, attempt in enumerate(result.get("attempts", [])):
                program = Path(attempt.get("attempt_dir", result["collection_attempt_dir"])) / "program.py"
                evidence.append({**cell, "attempt_id": f"{cell['item_id']}:{attempt_index}",
                    "family": campaign.split.get("families", {}).get(cell["task"], "unknown"),
                    "outcome": attempt.get("outcome", result.get("outcome")), "failure": attempt.get("failure"),
                    "replay": attempt.get("replay", {}), "origin": "generated",
                    "source": program.read_text() if program.is_file() else ""})
        campaign.add_train_evidence(evidence)
        if any(row.get("status") == "infra_error" or row.get("execution_complete") is False for row in rows):
            raise RuntimeError("train collection incomplete; resume the sealed allocation")


def frozen_sources(config, split):
    """Freeze implementation bytes as well as scalar evaluator settings."""
    root = Path(__file__).resolve().parents[3]
    relative_paths = [
        "tools/fede/robotwin_worker/grader.py", "tools/fede/robotwin_worker/detectors.py",
        "tools/fede/robotwin_worker/instrument.py", "tools/fede/robotwin_worker/executor.py",
        "tools/fede/robotwin_worker/facade.py", "tools/fede/robotwin_worker/actors.py",
        "tools/fede/robotwin_worker/native_monitors.py", "tools/fede/robotwin_worker/task_runtime.py",
        "tools/fede/robotwin_worker/server.py", "src/fede_runtime/gate.py",
        "src/fede_runtime/contracts.py", "src/fede_runtime/monitors.py",
        "src/fede_runtime/taxonomy.py", "src/fede/recovery/checkpoints.py",
        "src/fede/recovery/controller.py", "src/fede/recovery/native.py",
        "src/fede/execution.py", "src/fede/worker_pool.py", "src/fede/evaluation/stats.py",
        "src/fede/generation/task_prompt.py", "src/fede/generation/prompts.py",
        "src/fede/generation/feedback.py", "src/fede/generation/visual_feedback.py",
    ]
    paths = [root / path for path in relative_paths]
    # Freeze the actual implementation tree rather than an indefinitely
    # maintained allowlist: new gates, monitors, appearance/replay handlers or
    # provider adapters must not silently escape a running RSI experiment.
    for directory in (root / "src/fede", root / "src/fede_runtime", root / "tools/fede/robotwin_worker"):
        paths.extend(directory.rglob("*.py"))
    backend_root = config.get("backend", {}).get("root")
    if backend_root:
        backend_root = Path(backend_root)
        paths.append(backend_root / "envs" / "_base_task.py")
        paths.extend((backend_root / "envs").rglob("*.py"))
        paths.extend(backend_root / "envs" / f"{task}.py"
                     for partition in split["splits"].values() for task in partition)
    return {"grader_config": copy.deepcopy(config.get("grader", {})),
            "monitor_config": copy.deepcopy(config.get("monitor", {})),
            "execution_config": {key: copy.deepcopy(config.get(key, {})) for key in
                                 ("backend", "execution", "recovery", "budget")},
            "files": {str(path): "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
                      if path.is_file() else None for path in sorted(set(paths))}}
