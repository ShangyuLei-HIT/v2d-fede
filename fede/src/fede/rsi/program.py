"""Content-bound program development over a frozen, backend-neutral case matrix.

This is the shared development ledger. Native adapters supply verdicts; the
ledger never infers task success from process exit or from an earlier revision.
"""
from __future__ import annotations

import ast
import copy
import difflib
import fcntl
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .task_debug import TaskDebugProtocol, TaskDebugSession

CONTRACTS = ("action_contract", "information_contract", "grader", "runtime", "harness", "budget")


def digest(value: bytes | str | dict | list) -> str:
    if isinstance(value, (dict, list)):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if isinstance(value, str):
        value = value.encode("utf-8")
    return "sha256:" + hashlib.sha256(value).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def native_result_path(directory: Path) -> Path:
    """Keep a corrupt worker file intact and select its explicit supervisor projection."""
    original = directory / "result.json"
    projection = directory / "supervisor_result.json"
    if original.is_file():
        try:
            value = load(original)
            if isinstance(value, dict) and (not projection.is_file() or "steps_executed" in value and "native_success" in value):
                return original
        except json.JSONDecodeError:
            pass
    return projection if projection.is_file() else original


def write_new(path: Path, value: Any) -> None:
    """Append immutable evidence; interrupted identical writes are resumable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    descriptor, temporary = tempfile.mkstemp(prefix=".new-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"immutable evidence changed: {path}") from None
    finally:
        os.unlink(temporary)


def normalize_source(source: str) -> str:
    """Canonicalize only at revision admission, before hashing actual bytes."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("program source must be nonempty UTF-8 text")
    return source.replace("\r\n", "\n").replace("\r", "\n").strip() + "\n"


def static_check(source: str, backend: str) -> None:
    ast.parse(source)
    if backend == "eal":
        from fede.eal.offline_cap import parse_source
        if parse_source(source) != source:
            raise ValueError("EAL canonical program bytes would change at execution")
    elif backend == "aspire_robosuite":
        from tools.fede.aspire_native_worker import check_source
        check_source(source)
    else:
        raise ValueError("unsupported native backend")


def freeze_config(config: dict) -> dict:
    result = copy.deepcopy(config)
    if result.get("backend") not in {"eal", "aspire_robosuite"} or not result.get("task"):
        raise ValueError("task and supported backend are required")
    if result.get("evidence_mode", "native") not in {"native", "synthetic"}:
        raise ValueError("evidence_mode must be native or synthetic")
    contracts = result.get("contracts", {})
    if any(not contracts.get(name) for name in CONTRACTS):
        raise ValueError("all action/information/grader/runtime/harness/budget contracts are required")
    result["contract_hashes"] = {name: digest(contracts[name]) for name in CONTRACTS}
    cases = result.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("a nonempty frozen case matrix is required")
    ids = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or not re.fullmatch(r"[A-Za-z0-9_.-]+", case.get("case_id", "")):
            raise ValueError("each case requires a safe explicit case_id")
        if case["case_id"] in ids:
            raise ValueError("duplicate case_id")
        ids.add(case["case_id"])
        for name in ("scene_seed", "execution_seed"):
            if type(case.get(name)) is not int or case[name] < 0:
                raise ValueError("each case requires nonnegative " + name)
        if not case.get("asset_family") or not case.get("condition"):
            raise ValueError("asset_family and condition are frozen case axes")
        if case.get("task", result["task"]) != result["task"]:
            raise ValueError("case task differs from session task")
        case["task"] = result["task"]
        if case.get("scene_manifest"):
            path = Path(case["scene_manifest"]).resolve()
            actual = digest(path.read_bytes())
            if case.get("scene_manifest_hash", actual) != actual:
                raise ValueError("scene manifest hash mismatch")
            case.update(scene_manifest=str(path), scene_manifest_hash=actual)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", case.get("scene_manifest_hash", "")):
            raise ValueError("each case requires a content-bound scene manifest hash")
        case["case_index"] = index
        case.pop("case_hash", None)
        case["case_hash"] = digest(case)
    dependencies = result.get("dependencies", {})
    if not isinstance(dependencies, dict) or not dependencies:
        raise ValueError("the executable dependency closure must be explicitly registered")
    manifest = {}
    for name, value in sorted(dependencies.items()):
        if not re.fullmatch(r"[A-Za-z0-9_./+-]+", name) or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError("invalid dependency logical path")
        path = Path(value).resolve()
        snapshot_suffixes = {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".xml", ".urdf", ".sh", ".cfg", ".txt", ".ini"}
        manifest[name] = {"path": str(path), "sha256": digest(path.read_bytes()),
                          "storage": "snapshot" if path.suffix.lower() in snapshot_suffixes else "immutable_reference"}
    result["dependencies"] = {name: row["path"] for name, row in manifest.items()}
    result["dependency_manifest"] = manifest
    result["case_matrix_hash"] = digest(cases)
    result.setdefault("release_min_successes", len(cases))
    minimum = result["release_min_successes"]
    if type(minimum) is not int or not 1 <= minimum <= len(cases):
        raise ValueError("release_min_successes must be preregistered within the full matrix")
    result.setdefault("repetitions", 1)
    if type(result["repetitions"]) is not int or result["repetitions"] < 1:
        raise ValueError("repetitions must be a positive preregistered count")
    return result


class ProgramSession:
    """One frozen program-development protocol; explicit parents and full matrices."""

    def __init__(self, root: str | Path, config: dict | None = None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        frozen_path = self.root / "protocol.json"
        if frozen_path.exists():
            document = load(frozen_path)
            self.config = document["config"]
            if document["protocol_hash"] != digest(self.config):
                raise ValueError("frozen protocol integrity mismatch")
            if config is not None and freeze_config(config) != self.config:
                raise ValueError("frozen program protocol changed")
        else:
            if config is None:
                raise ValueError("new session requires a frozen configuration")
            self.config = freeze_config(config)
            write_new(frozen_path, {"schema": "fede.continuous_program.protocol.v1", "config": self.config,
                                    "protocol_hash": digest(self.config)})
        self.protocol_hash = digest(self.config)
        limits = self.config.get("session_limits", {})
        limits = dict(limits)
        contract_wall = self.config["contracts"]["budget"].get("session_wall_seconds") if isinstance(self.config["contracts"]["budget"], dict) else None
        if contract_wall is not None:
            if "max_wall_seconds" in limits and limits["max_wall_seconds"] != contract_wall:
                raise ValueError("session wall limits contradict the frozen budget contract")
            limits["max_wall_seconds"] = contract_wall
        protocol = TaskDebugProtocol(task=self.config["task"],
            backend="case_matrix:" + self.config["backend"],
            train_seeds=tuple(range(len(self.config["cases"]))), selection_seeds=(), test_seeds=(),
            min_skill_verification_seeds=1, **limits)
        self.learning = TaskDebugSession(self.root / "learning", protocol)
        from fede.continuous_runtime import ContinuousRuntime
        runtime_root = self.root / "runtime/session"
        if (runtime_root / "runtime_manifest.json").is_file():
            self.runtime = ContinuousRuntime.load(runtime_root)
        else:
            limit = float(protocol.max_wall_seconds)
            elapsed = max(float(self.learning.budget["wall_seconds"]),
                          max(0., time.time() - frozen_path.stat().st_mtime))
            self.runtime = ContinuousRuntime.create(runtime_root,
                {"campaign_id": str(self.config.get("campaign_id", self.learning.session_id)),
                 "session_id": self.learning.session_id}, scope="session", limit_s=limit,
                reserve_s=float(self.config.get("session_finalize_reserve_seconds", min(5., limit * .05))),
                elapsed_s=elapsed)
        self._verify_bundles()
        self._reconcile_receipts()
        self._head_state()

    def _head_state(self) -> dict:
        """Replay immutable pointer decisions; never infer a head from latest."""
        state = {"best_experimental": None, "production_release": None}
        previous_hash = None
        for sequence, path in enumerate(sorted((self.root / "decisions/heads").glob("head-*.json"))):
            event = load(path)
            identity = {key: value for key, value in event.items() if key != "decision_hash"}
            head = event.get("head")
            if (event.get("sequence") != sequence or event.get("previous_decision_hash") != previous_hash
                    or event.get("protocol_hash") != self.protocol_hash or digest(identity) != event.get("decision_hash")
                    or head not in state or event.get("previous_value") != state[head]):
                raise ValueError("immutable program head decision history changed")
            value = event["value"]
            if value is not None:
                bundle = self.bundle(value["revision_id"])
                if value.get("bundle_hash") != bundle["bundle_hash"]:
                    raise ValueError("program head refers to a different executable bundle")
                if head == "production_release":
                    release_path = self.root / "releases" / (value["revision_id"] + ".json")
                    release = load(release_path)
                    if (value.get("release_manifest_sha256") != digest(release_path.read_bytes())
                            or value.get("release_hash") != release.get("release_hash")):
                        raise ValueError("production release head identity changed")
            state[head] = value
            previous_hash = event["decision_hash"]
        return {**state, "last_decision_hash": previous_hash}

    def _change_head(self, head: str, value: dict | None, *, reason: str, evidence_refs: list[str]) -> dict:
        if head not in {"best_experimental", "production_release"} or not isinstance(reason, str) or not reason.strip():
            raise ValueError("a supported independent head and explicit reason are required")
        directory = self.root / "decisions/heads"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self._head_state()
            paths = sorted(directory.glob("head-*.json"))
            if paths:
                last = load(paths[-1])
                if (last["head"], last["value"], last["reason"], last["evidence_refs"]) == (head, value, reason, evidence_refs):
                    return last
            identity = {"schema": "fede.program_head.decision.v1", "sequence": len(paths),
                "protocol_hash": self.protocol_hash, "head": head, "previous_value": state[head],
                "value": value, "reason": reason, "evidence_refs": evidence_refs,
                "previous_decision_hash": state["last_decision_hash"]}
            event = {**identity, "decision_hash": digest(identity)}
            write_new(directory / f"head-{len(paths):06d}.json", event)
            return event

    @property
    def best_experimental_revision_id(self) -> str | None:
        value = self._head_state()["best_experimental"]
        return value["revision_id"] if value else None

    @property
    def production_release(self) -> dict | None:
        return copy.deepcopy(self._head_state()["production_release"])

    def select_parent(self, policy: str) -> str:
        if policy == "champion":
            identity = self.learning.best_validated_revision_id
        elif policy == "exploration":
            identity = self.best_experimental_revision_id
        elif policy == "release":
            release = self.production_release
            identity = release["revision_id"] if release else None
        else:
            raise ValueError("parent policy must explicitly select champion, exploration or release")
        if identity is None:
            raise ValueError("selected parent policy has no registered head: " + policy)
        self.bundle(identity)
        return identity

    def retain_exploration(self, revision_id: str, *, reason: str, evidence_refs: list[str]) -> dict:
        """Keep an explicit research branch without claiming validation or gain."""
        bundle = self.bundle(revision_id)
        matrix = self.matrix(revision_id)
        allowed = {bundle["bundle_hash"], bundle["patch_sha256"],
                   *(r["native_receipt_sha256"] for row in matrix for r in row["receipts"])}
        if (not isinstance(evidence_refs, list) or not evidence_refs
                or any(not isinstance(ref, str) or ref not in allowed for ref in evidence_refs)):
            raise ValueError("exploration evidence must cite this candidate bundle, patch or native receipts")
        value = {"revision_id": revision_id, "bundle_hash": bundle["bundle_hash"],
                 "validation_status": "complete_matrix" if all(row["complete"] for row in matrix) else "inconclusive",
                 "native_improvement_demonstrated": False,
                 "selection_basis": "explicit evidence-bound exploration decision; no action-count progress proxy"}
        return self._change_head("best_experimental", value, reason=reason, evidence_refs=evidence_refs)

    def clear_exploration(self, *, reason: str) -> dict:
        return self._change_head("best_experimental", None, reason=reason, evidence_refs=[])

    def scoped_runtime(self, kind, identifier, *, limit_s, reserve_s=0., parent=None):
        from fede.continuous_runtime import ContinuousRuntime
        root = self.root / "runtime" / kind / identifier
        if (root / "runtime_manifest.json").exists():
            return ContinuousRuntime.load(root)
        base = parent or self.runtime
        field = {"requests": "request_id", "candidates": "candidate_id", "episodes": "episode_id"}[kind]
        return ContinuousRuntime.create(root, {**base.identity, field: identifier}, scope=kind.rstrip("s"),
                                        parent=base, limit_s=limit_s, reserve_s=reserve_s)

    def dispatch_timeout(self, maximum, *, runtime=None):
        reserved = self.native_usage_accounting()["uncertain_reserved_steps"]
        if reserved and self.learning.remaining_budget("sim_steps") - reserved < 5000:
            raise ValueError("uncertain native usage leaves insufficient frozen simulation budget")
        timeout = min((runtime or self.runtime).admit(maximum),
                      float(self.learning.remaining_budget("wall_seconds")))
        if timeout <= 0:
            raise ValueError("session wall budget exhausted before dispatch")
        return timeout

    def _reserve_native_uncertainty(self, physical_id, accounting, *, execution_role="program_validation"):
        value = {"schema": "fede.native_usage.reservation.v1", "physical_episode_id": physical_id,
            "execution_role": execution_role, "protocol_hash": self.protocol_hash,
            "accounting": accounting, "reservation_upper_bound": accounting["horizon_upper_bound"],
            "reservation_is_not_exact_usage": True}
        write_new(self.root / "native_usage_reservations" / (digest(physical_id)[7:] + ".json"), value)
        return value

    def native_usage_accounting(self):
        reservations = []
        total = 0
        settlements = self.learning._state.get("cost_settlements", {})
        for path in sorted((self.root / "native_usage_reservations").glob("*.json")):
            row = load(path)
            if row["protocol_hash"] != self.protocol_hash:
                raise ValueError("native usage reservation belongs to another protocol")
            if row["execution_role"] != "program_validation":
                continue
            observed = settlements.get(row["physical_episode_id"], {}).get("costs", {}).get("sim_steps", 0)
            remaining = max(0, row["reservation_upper_bound"] - observed)
            total += remaining
            reservations.append({**row, "observed_steps_settled": observed, "remaining_reservation": remaining})
        return {"observed_steps_in_legacy_budget_counter": self.learning.budget["sim_steps"],
                "uncertain_reserved_steps": total, "reservations": reservations,
                "actual_total_is_exact": not reservations}

    def verify_dependencies(self) -> None:
        for name, row in self.config["dependency_manifest"].items():
            path = Path(row["path"])
            if not path.is_file() or digest(path.read_bytes()) != row["sha256"]:
                raise ValueError("execution dependency drift: " + name)
        for case in self.config["cases"]:
            if case.get("scene_manifest") and digest(Path(case["scene_manifest"]).read_bytes()) != case["scene_manifest_hash"]:
                raise ValueError("frozen scene drift: " + case["case_id"])

    def verify_execution_source(self) -> None:
        """A caller importing another workspace cannot merely reuse its labels."""
        executing_root = Path(__file__).resolve().parents[3]
        for name, entry in self.config["dependency_manifest"].items():
            if not name.startswith("workspace/"):
                continue
            actual = executing_root / name.removeprefix("workspace/")
            if not actual.is_file() or digest(actual.read_bytes()) != entry["sha256"]:
                raise ValueError("executing workspace differs from the frozen bundle source: " + name)

    def _verify_bundles(self) -> None:
        for revision in self.learning.revisions:
            directory = self.root / "programs" / revision.revision_id
            if not (directory / "bundle.json").is_file():
                # A crash after the TaskDebug revision write can be reconciled
                # only by repeating the identical admission, never by execution.
                continue
            self.bundle(revision.revision_id)

    def _reconcile_receipts(self) -> None:
        for revision in self.learning.revisions:
            if not (self.root / "programs" / revision.revision_id / "bundle.json").is_file():
                continue
            for matrix_row in self.matrix(revision.revision_id):
                case = next(c for c in self.config["cases"] if c["case_id"] == matrix_row["case_id"])
                for row in matrix_row["receipts"]:
                    self._record_learning(row, case)

    def _record_learning(self, row: dict, case: dict) -> None:
        self.learning.record_episode(row["revision_id"], case["case_index"], success=row["task_success"],
            execution_complete=row["execution_complete"], error=str(row["error"]) if row["error"] else None,
            physical_episode_id=row["physical_episode_id"], evidence=row, costs={})
        costs = {"wall_seconds": row["wall_seconds"]}
        if row["native_action_count"] is not None:
            costs["sim_steps"] = row["native_action_count"]
        self.learning.settle_costs(row["physical_episode_id"], costs)
        if row.get("native_action_accounting", {}).get("exact") is False:
            self._reserve_native_uncertainty(row["physical_episode_id"], row["native_action_accounting"],
                                             execution_role=row["execution_role"])

    def bundle(self, revision_id: str) -> dict:
        revision = self.learning.get_revision(revision_id)
        directory = self.root / "programs" / revision_id
        document = load(directory / "bundle.json")
        identity = {key: value for key, value in document.items() if key != "bundle_hash"}
        if digest(identity) != document["bundle_hash"] or document["protocol_hash"] != self.protocol_hash:
            raise ValueError("program bundle identity mismatch")
        if (digest((directory / "program.py").read_bytes()) != document["program_bytes_sha256"]
                or document["program_bytes_sha256"] != revision.source_hash):
            raise ValueError("program bytes mismatch")
        if document["source_manifest"] != self.config["dependency_manifest"]:
            raise ValueError("dependency manifest mismatch")
        for name, row in document["source_manifest"].items():
            path = (directory / "dependencies" / name) if row["storage"] == "snapshot" else Path(row["path"])
            if digest(path.read_bytes()) != row["sha256"]:
                raise ValueError("frozen bundle dependency changed: " + name)
        patch = load(directory / "patch.json")
        if digest(patch) != document["patch_sha256"]:
            raise ValueError("repair patch identity mismatch")
        return document

    def add_revision(self, *, program: str | None = None, parent_revision_id: str | None = None,
                     proposal: dict | None = None, provenance: dict | None = None) -> dict:
        self.verify_dependencies()
        if self.learning.revisions and not parent_revision_id and any(
                (self.root / "programs" / r.revision_id / "bundle.json").is_file() for r in self.learning.revisions):
            raise ValueError("an explicit champion or exploration parent is required")
        if parent_revision_id is None:
            if proposal is not None or program is None:
                raise ValueError("bootstrap requires a complete source")
            source = normalize_source(program)
            patch = {"kind": "bootstrap", "hypothesis": (provenance or {}).get("hypothesis", "initial executable task program")}
        else:
            parent_bundle = self.bundle(parent_revision_id)
            parent_source = (self.root / "programs" / parent_revision_id / "program.py").read_text()
            if not isinstance(proposal, dict) or proposal.get("base_hash") != parent_bundle["program_bytes_sha256"]:
                raise ValueError("repair requires the exact explicit parent base_hash")
            if not proposal.get("hypothesis") or not proposal.get("evidence_refs") or not proposal.get("expected_effect"):
                raise ValueError("repair requires hypothesis, evidence_refs and expected_effect")
            available = {r["native_receipt_sha256"] for row in self.matrix(parent_revision_id) for r in row["receipts"]}
            if (not isinstance(proposal["evidence_refs"], list)
                    or any(ref not in available for ref in proposal["evidence_refs"])):
                raise ValueError("repair evidence_refs must cite registered parent native receipts")
            if proposal.get("kind", "edits") == "rewrite":
                if not proposal.get("rewrite_reason") or not isinstance(proposal.get("program"), str):
                    raise ValueError("explicit rewrite requires full source and a reason")
                source = normalize_source(proposal["program"])
            else:
                from tools.fede.aspire_program_edits import apply_program_edits
                edited = apply_program_edits(parent_source, source_sha256=proposal["base_hash"],
                    edits=proposal.get("edits"), max_replaced_fraction=self.config.get("max_replaced_fraction", .5))
                source = edited["program"] + "\n"
            if source == parent_source:
                raise ValueError("repair has no executable source change")
            patch = {**copy.deepcopy(proposal), "parent_revision_id": parent_revision_id,
                     "diff": "".join(difflib.unified_diff(parent_source.splitlines(True), source.splitlines(True),
                                                         fromfile=parent_revision_id, tofile="candidate"))}
        static_check(source, self.config["backend"])
        hypothesis = {"hypothesis": patch["hypothesis"], "patch_sha256": digest(patch),
                      "generation_provenance": provenance or {}}
        # Repeating admission after an interrupted bundle write is idempotent.
        matching = [r for r in self.learning.revisions if r.source == source and r.hypothesis == hypothesis
                    and r.parent_revision_id == parent_revision_id]
        if parent_revision_id is None and self.learning.revisions and not matching:
            raise ValueError("interrupted bootstrap may only resume its identical source and provenance")
        revision = matching[-1] if matching else self.learning.add_revision(source, hypothesis, parent_revision_id)
        directory = self.root / "programs" / revision.revision_id
        directory.mkdir(parents=True, exist_ok=True)
        program_path = directory / "program.py"
        self._write_bytes(program_path, source.encode())
        for name, row in self.config["dependency_manifest"].items():
            if row["storage"] == "snapshot":
                self._write_bytes(directory / "dependencies" / name, Path(row["path"]).read_bytes())
        write_new(directory / "patch.json", patch)
        identity = {"schema": "fede.task_program.bundle.v1", "revision_id": revision.revision_id,
            "parent_revision_id": parent_revision_id, "task_id": self.config["task"],
            "program_bytes_sha256": digest(program_path.read_bytes()), "patch_sha256": digest(patch),
            "source_manifest": self.config["dependency_manifest"],
            "skill_implementation_hashes": self.config.get("skill_implementation_hashes", {}),
            "controller_hashes": self.config.get("controller_hashes", {}),
            "resolved_config_hash": digest(self.config), "protocol_hash": self.protocol_hash,
            "case_matrix_hash": self.config["case_matrix_hash"],
            "contract_hashes": self.config["contract_hashes"], "generation_provenance": provenance or {},
            "repair_evidence_ids": (proposal or {}).get("evidence_refs", []),
            "hypothesis": patch["hypothesis"], "expected_effect": (proposal or {}).get("expected_effect"),
            "agent_bundle_hash": self.config.get("agent_bundle_hash"),
            "evidence_mode": self.config.get("evidence_mode", "native")}
        document = {**identity, "bundle_hash": digest(identity)}
        write_new(directory / "bundle.json", document)
        return self.bundle(revision.revision_id)

    @staticmethod
    def _write_bytes(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".new-", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError("immutable program dependency changed: " + str(path)) from None
        finally:
            os.unlink(temporary)

    def repair_context(self, parent_revision_id: str) -> dict:
        bundle = self.bundle(parent_revision_id)
        native_evidence = []
        for row in self.matrix(parent_revision_id):
            for receipt in row["receipts"]:
                directory = Path(receipt["native_receipt_path"]).parent
                item = {"evidence_id": receipt["native_receipt_sha256"], "case_id": row["case_id"],
                        "native_receipt": load(Path(receipt["native_receipt_path"])), "attached_images": []}
                for filename in ("public_feedback.json", "generation_feedback.json", "host/predicate_breakdown.json"):
                    path = directory / filename
                    if path.is_file():
                        item[filename] = load(path)
                images = sorted({*directory.glob("media/*.png"), *directory.glob("media/*.jpg")})
                if images:
                    item["attached_images"] = [str(images[i]) for i in sorted({0, len(images) // 2, len(images) - 1})]
                native_evidence.append(item)
        return {"schema": "fede.program_repair_context.v1", "parent_bundle": bundle,
            "parent_source": (self.root / "programs" / parent_revision_id / "program.py").read_text(),
            "base_hash": bundle["program_bytes_sha256"],
            "dependency_sources": {name: (self.root / "programs" / parent_revision_id / "dependencies" / name).read_text()
                                   for name in generation_source_names(self.config)},
            "full_case_matrix": copy.deepcopy(self.config["cases"]),
            "matrix": self.matrix(parent_revision_id),
            "native_evidence": native_evidence,
            "previous_hypotheses": [r.hypothesis for r in self.learning.revisions],
            "successful_case_constraints": [row["case_id"] for row in self.matrix(parent_revision_id) if row["success"] is True],
            "information_contract": copy.deepcopy(self.config["contracts"]["information_contract"])}

    def matrix(self, revision_id: str) -> list[dict]:
        bundle = self.bundle(revision_id)
        rows = []
        for case in self.config["cases"]:
            receipts = []
            for repetition in range(self.config["repetitions"]):
                path = self.root / "validation" / revision_id / case["case_id"] / f"repeat-{repetition:03d}" / "receipt.json"
                if path.is_file():
                    receipt = load(path)
                    self._validate_receipt(receipt, bundle, case)
                    if receipt.get("repetition") != repetition:
                        raise ValueError("receipt belongs to another preregistered repetition")
                    receipts.append(receipt)
            complete = len(receipts) == self.config["repetitions"] and all(r["execution_complete"] for r in receipts)
            rows.append({"case_id": case["case_id"], "case_hash": case["case_hash"],
                "complete": complete, "success": all(r["task_success"] for r in receipts) if complete else None,
                "receipts": receipts})
        return rows

    def _validate_receipt(self, receipt: dict, bundle: dict, case: dict) -> None:
        expected = {"revision_id": bundle["revision_id"], "bundle_hash": bundle["bundle_hash"], "case_id": case["case_id"],
            "case_hash": case["case_hash"], "protocol_hash": self.protocol_hash,
            "program_bytes_sha256": bundle["program_bytes_sha256"],
            "contract_hashes": self.config["contract_hashes"],
            "agent_bundle_hash": self.config.get("agent_bundle_hash"),
            "evidence_mode": self.config.get("evidence_mode", "native")}
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise ValueError("receipt belongs to another bundle, case, agent or protocol")
        if type(receipt.get("execution_complete")) is not bool or (receipt.get("task_success") is not None
                and type(receipt["task_success"]) is not bool):
            raise ValueError("native receipt requires typed terminal verdicts")
        if receipt["execution_complete"] and type(receipt.get("task_success")) is not bool:
            raise ValueError("complete execution requires a native verdict")
        path = Path(receipt["native_receipt_path"])
        if digest(path.read_bytes()) != receipt["native_receipt_sha256"]:
            raise ValueError("underlying native receipt changed")
        if receipt.get("parent_attempt_id") is not None or receipt.get("attempt_kind") != "initial":
            raise ValueError("recovery attempts cannot stand in for reset program validation")
        unknown_count = receipt.get("native_action_count") is None and receipt["execution_complete"] is False and receipt.get("native_action_accounting", {}).get("kind") == "unknown"
        if not unknown_count and (type(receipt.get("native_action_count")) is not int or receipt["native_action_count"] < 0):
            raise ValueError("native action count must be a nonnegative integer")
        if receipt["evidence_mode"] == "native":
            native = load(path)
            expected_native = {"agent_bundle_hash": self.config.get("agent_bundle_hash"),
                "program_bundle_hash": bundle["bundle_hash"], "case_hash": case["case_hash"],
                "protocol_hash": self.protocol_hash, "budget_hash": self.config["contract_hashes"]["budget"]}
            if any(native.get(key) != value for key, value in expected_native.items()):
                raise ValueError("native worker did not bind the registered bundle/case/protocol identities")
            if self.config["backend"] == "aspire_robosuite" and (
                    native.get("task") != self.config["task"] or native.get("seed") != case["execution_seed"]):
                raise ValueError("native task or execution seed differs from frozen case")
            verdict, complete, actions, program_hash = native_verdict(native, self.config["backend"])
            if (receipt["task_success"], receipt["execution_complete"], receipt["native_action_count"]) != (verdict, complete, actions):
                raise ValueError("validation verdict contradicts the frozen native result")
            if program_hash is not None and program_hash != bundle["program_bytes_sha256"]:
                raise ValueError("native result executed different source bytes")

    def record(self, revision_id: str, case_id: str, repetition: int, native_receipt: Path,
               *, task_success: bool | None, execution_complete: bool, native_action_count: int | None = 0,
               error: Any = None, physical_episode_id: str | None = None, wall_seconds: float = 0.,
               synthetic: bool = False) -> dict:
        bundle = self.bundle(revision_id)
        case = next(row for row in self.config["cases"] if row["case_id"] == case_id)
        if type(repetition) is not int or not 0 <= repetition < self.config["repetitions"]:
            raise ValueError("repetition outside preregistered matrix")
        if synthetic != (self.config.get("evidence_mode", "native") == "synthetic"):
            raise ValueError("synthetic/native evidence modes cannot be mixed")
        directory = self.root / "validation" / revision_id / case_id / f"repeat-{repetition:03d}"
        previous = load(directory / "receipt.json") if (directory / "receipt.json").exists() else None
        row = {"schema": "fede.program_validation.receipt.v1", "revision_id": revision_id,
            "bundle_hash": bundle["bundle_hash"], "case_id": case_id, "case_hash": case["case_hash"],
            "protocol_hash": self.protocol_hash, "program_bytes_sha256": bundle["program_bytes_sha256"],
            "contract_hashes": self.config["contract_hashes"], "agent_bundle_hash": self.config.get("agent_bundle_hash"),
            "evidence_mode": self.config.get("evidence_mode", "native"), "repetition": repetition,
            "execution_role": "program_validation", "attempt_kind": "initial", "parent_attempt_id": None,
            "physical_episode_id": physical_episode_id or (previous or {}).get("physical_episode_id") or "physical_" + uuid.uuid4().hex,
            "task_success": task_success, "execution_complete": execution_complete,
            "native_action_count": native_action_count, "error": error, "wall_seconds": wall_seconds,
            "native_receipt_path": str(Path(native_receipt).resolve()),
            "native_receipt_sha256": digest(Path(native_receipt).read_bytes())}
        native = load(Path(native_receipt))
        if native.get("native_action_accounting"):
            row["native_action_accounting"] = native["native_action_accounting"]
        self._validate_receipt(row, bundle, case)
        write_new(directory / "receipt.json", row)
        self._record_learning(row, case)
        return row

    def consider(self, revision_id: str) -> dict:
        matrix = self.matrix(revision_id)
        if any(not row["complete"] for row in matrix):
            decision = {"revision_id": revision_id, "status": "inconclusive", "accepted": False,
                "reason": "same-bundle full case matrix required", "missing_cases": [r["case_id"] for r in matrix if not r["complete"]]}
        else:
            decision = self.learning.consider_revision(revision_id)
        write_new(self.root / "decisions" / (f"{revision_id}-{digest(decision)[7:19]}.json"), decision)
        return decision

    def freeze(self, revision_id: str) -> dict:
        bundle = self.bundle(revision_id)
        self.verify_dependencies()
        matrix = self.matrix(revision_id)
        successes = sum(row["success"] is True for row in matrix)
        if any(not row["complete"] for row in matrix) or successes < self.config["release_min_successes"]:
            raise ValueError("production release requires the preregistered full-matrix reliability gate")
        if self.learning.best_validated_revision_id != revision_id:
            raise ValueError("only the validated champion may be released")
        identity = {"schema": "fede.program_release.v1", "bundle": bundle,
            "case_matrix_hash": self.config["case_matrix_hash"], "matrix": matrix,
            "release_min_successes": self.config["release_min_successes"], "evidence_mode": self.config.get("evidence_mode", "native")}
        if self.config.get("applicability_scope_plan_hash") is not None:
            identity["applicability_scope_plan_hash"] = self.config["applicability_scope_plan_hash"]
        release = {**identity, "release_hash": digest(identity)}
        write_new(self.root / "releases" / (revision_id + ".json"), release)
        self.activate_release(revision_id, reason="frozen validated champion passed the preregistered release gate")
        return release

    def activate_release(self, revision_id: str, *, reason: str) -> dict:
        """Select an already frozen qualified release, including explicit rollback."""
        path = self.root / "releases" / (revision_id + ".json")
        release = load(path)
        identity = {key: value for key, value in release.items() if key != "release_hash"}
        bundle = self.bundle(revision_id)
        matrix = self.matrix(revision_id)
        if (digest(identity) != release.get("release_hash") or release.get("bundle") != bundle
                or release.get("case_matrix_hash") != self.config["case_matrix_hash"]
                or release.get("matrix") != matrix
                or release.get("applicability_scope_plan_hash") != self.config.get("applicability_scope_plan_hash")
                or any(not row["complete"] for row in matrix)
                or sum(row["success"] is True for row in matrix) < self.config["release_min_successes"]
                or release.get("release_min_successes") != self.config["release_min_successes"]):
            raise ValueError("release activation requires its immutable full-matrix release evidence")
        self.verify_dependencies()
        value = {"revision_id": revision_id, "bundle_hash": bundle["bundle_hash"],
            "release_hash": release["release_hash"], "release_manifest_sha256": digest(path.read_bytes()),
            "case_matrix_hash": release["case_matrix_hash"], "evidence_mode": release["evidence_mode"],
            "eligible_for_collection": release["evidence_mode"] == "native"}
        return self._change_head("production_release", value, reason=reason,
                                 evidence_refs=[value["release_manifest_sha256"]])

    def status(self) -> dict:
        return {"session": str(self.root), "protocol_hash": self.protocol_hash,
            "native_usage_accounting": self.native_usage_accounting(),
            "runtime": {"path": str(self.runtime.root), "remaining_wall_seconds": self.runtime.remaining(),
                        "budget_hash": self.runtime.manifest["budget_hash"]},
            "latest_candidate": self.learning.latest_revision_id,
            "best_experimental": self.best_experimental_revision_id,
            "best_validated": self.learning.best_validated_revision_id,
            "production_release": self.production_release,
            "head_decisions_path": str(self.root / "decisions/heads"),
            "budget": self.learning.budget,
            "revisions": [{"revision_id": r.revision_id, "parent_revision_id": r.parent_revision_id,
                           "matrix": self.matrix(r.revision_id)} for r in self.learning.revisions]}


def native_verdict(result: dict, backend: str) -> tuple:
    """Extract terminal native facts without converting unknown to false."""
    if backend == "aspire_robosuite":
        complete = result.get("execution_complete") is True and not result.get("infrastructure_failure")
        success = result.get("native_success") if complete else None
        actions = result.get("steps_executed", 0)
        program_hash = result.get("program_hash")
    elif backend == "eal":
        outcome = result.get("offline_task_outcome", {})
        complete = (outcome.get("status") == "valid"
                    and result.get("native_execution_verification_status") == "passed")
        if result.get("truncated") is True or outcome.get("truncated") is True or result.get("failure_class") == "budget_exhausted":
            complete = False
        success = outcome.get("task_success") if complete else None
        actions = result.get("levels", {}).get("V3", {}).get("measurements", {}).get("actions", 0)
        program_hash = result.get("data_engine_program", {}).get("program_sha256")
    else:
        raise ValueError("unsupported native backend")
    if complete and type(success) is not bool:
        raise ValueError("native evaluator did not return a boolean verdict")
    if actions is None and not complete and result.get("native_action_accounting", {}).get("kind") == "unknown":
        return success, complete, None, program_hash
    if type(actions) is not int or actions < 0:
        raise ValueError("invalid native action count")
    return success, complete, actions, program_hash


def generation_source_names(config: dict) -> list[str]:
    """Select relevant source modules; the complete closure stays reconstructable."""
    manifest = config["dependency_manifest"]
    explicit = config.get("generation_source_names")
    if explicit is not None:
        if (not isinstance(explicit, list) or any(name not in manifest or manifest[name]["storage"] != "snapshot"
                                                for name in explicit)):
            raise ValueError("generation_source_names must select snapshotted dependency modules")
        return explicit
    important = ("scripted.py", "offline_cap.py", "aspire_information.py", "tiago_exchange_program.py")
    return [name for name in manifest if Path(name).name in important]


def evaluate(session: ProgramSession, revision_id: str) -> dict:
    """Execute exactly one frozen program from reset on every registered case.

    Existing registrations without a committed result remain unresolved. They
    are never silently replayed, nor replaced by a new best-of-N attempt.
    """
    if session.config.get("evidence_mode", "native") != "native":
        raise ValueError("synthetic fixtures cannot launch native evaluation")
    bundle = session.bundle(revision_id)
    session.verify_dependencies()
    program = session.root / "programs" / revision_id / "program.py"
    for case in session.config["cases"]:
        for repetition in range(session.config["repetitions"]):
            directory = session.root / "validation" / revision_id / case["case_id"] / f"repeat-{repetition:03d}"
            if (directory / "receipt.json").is_file():
                continue
            registration_path = directory / "registration.json"
            newly_registered = not registration_path.exists()
            if not registration_path.exists():
                if session.learning.remaining_budget("episodes") <= 0 or min(session.learning.remaining_budget("wall_seconds"), session.runtime.remaining()) <= 0:
                    raise ValueError("development session budget exhausted before native dispatch")
                directory.mkdir(parents=True, exist_ok=True)
                registration = {"physical_episode_id": "physical_" + uuid.uuid4().hex,
                    "bundle_hash": bundle["bundle_hash"], "case_hash": case["case_hash"],
                    "revision_id": revision_id, "case_id": case["case_id"], "repetition": repetition,
                    "registered_at_unix": time.time(), "execution_role": "program_validation",
                    "agent_bundle_hash": session.config.get("agent_bundle_hash")}
                write_new(registration_path, registration)
            else:
                registration = load(registration_path)
            native = directory / "native"
            result_path = native_result_path(native)
            if not native.exists() and newly_registered:
                session.verify_dependencies()
                candidate = session.scoped_runtime("candidates", revision_id,
                    limit_s=float(session.config.get("candidate_wall_seconds", session.learning.protocol.max_wall_seconds)))
                episode = session.scoped_runtime("episodes", registration["physical_episode_id"],
                    limit_s=float(session.config.get("attempt_wall_seconds", 7200. if session.config["backend"] == "eal" else 1000.)), parent=candidate)
                episode.register_work("native", registration["physical_episode_id"], native,
                    result_file="supervisor_receipt.json" if session.config["backend"] == "aspire_robosuite" else None)
                _run_scoped_case(session, case, program, native, registration, episode)
                result_path = native_result_path(native)
            elif not result_path.is_file():
                # A live or killed worker may own this registration. Inspection
                # and an explicit recovery decision are required before retry.
                write_new(directory / "unresolved.json", {"status": "unknown", "reason": "registered native attempt has no final receipt; not replayed",
                    "physical_episode_id": registration["physical_episode_id"]})
                runtime_root = session.root / "runtime/episodes" / registration["physical_episode_id"]
                if (runtime_root / "runtime_manifest.json").is_file():
                    from fede.continuous_runtime import ContinuousRuntime
                    pending = ContinuousRuntime.load(runtime_root)
                    if not (runtime_root / "runtime_seal.json").exists():
                        pending.reconcile_pending()
                continue
            result = load(result_path)
            verdict, complete, actions, _ = native_verdict(result, session.config["backend"])
            try:
                session.verify_dependencies()
            except ValueError as exc:
                write_new(directory / "protocol_violation.json", {"error": str(exc), "bundle_hash": bundle["bundle_hash"]})
                raise
            session.record(revision_id, case["case_id"], repetition, result_path,
                task_success=verdict, execution_complete=complete, native_action_count=actions,
                physical_episode_id=registration["physical_episode_id"], error=result.get("error") or result.get("reason"),
                wall_seconds=float(result.get("lifecycle", {}).get("wall_seconds", result.get("wall_duration_s", 0.))))
    session.runtime.checkpoint("evaluation_settled:" + revision_id)
    return {"matrix": session.matrix(revision_id), "decision": session.consider(revision_id)}


def _run_scoped_case(session, case, program, native, registration, runtime, *, respect_learning_budget=True):
    from fede.storage_quota import raise_if_native_quota

    stopped = threading.Event()

    def bind_process():
        while not stopped.wait(.02):
            if (native / "process.json").is_file():
                try:
                    runtime.bind_native_process(registration["physical_episode_id"])
                    return
                except (ValueError, json.JSONDecodeError, FileNotFoundError):
                    continue

    monitor = threading.Thread(target=bind_process, daemon=True, name="fede-native-registration")
    monitor.start()
    error = None
    try:
        with runtime.phase("native_execution", attempt_id=registration["physical_episode_id"]):
            if respect_learning_budget:
                _run_case(session, case, program, native, registration, runtime=runtime)
            else:
                _run_case(session, case, program, native, registration, runtime=runtime,
                          respect_learning_budget=False)
            raise_if_native_quota(native)
    except BaseException as exc:
        error = exc
        raise
    finally:
        stopped.set()
        monitor.join(timeout=1.)
        if not (isinstance(error, OSError) and error.errno == 122):
            runtime.finalize(status="aborted" if error else "complete",
                             reason=type(error).__name__ + ": " + str(error) if error else None)


def _run_case(session: ProgramSession, case: dict, program: Path, native: Path, registration: dict,
              *, runtime=None, respect_learning_budget=True) -> None:
    if callable(getattr(session, "verify_execution_source", None)):
        session.verify_execution_source()
    config = session.config
    nominal_timeout = float(config.get("attempt_wall_seconds", 7200. if config["backend"] == "eal" else 1000.))
    timeout = (session.dispatch_timeout(nominal_timeout, runtime=runtime) if respect_learning_budget else
               runtime.admit(nominal_timeout)) if runtime else nominal_timeout
    if config["backend"] == "eal":
        from fede.eal.scenes.native import run_native_attempt
        run_native_attempt(case["scene_manifest"], native, cap_program=program,
            agent_profile="offline_data_engine", timeout_s=timeout,
            effective_budget=config.get("effective_budget"), expected_versions=case.get("expected_versions"),
            journal_policy=config.get("journal_policy"),
            work_order=case.get("work_order"),
            execution_binding={"agent_bundle_hash": config.get("agent_bundle_hash"),
                "program_bundle_hash": registration["bundle_hash"], "case_hash": registration["case_hash"],
                "protocol_hash": session.protocol_hash, "budget_hash": config["contract_hashes"]["budget"],
                "physical_episode_id": registration["physical_episode_id"],
                "execution_role": registration.get("execution_role", "program_validation")},
            episode_context={"episode_id": registration["physical_episode_id"],
                "execution_seed": case["execution_seed"], "seed": case["scene_seed"], "repetition": registration["repetition"]})
        return
    from fede.eal.scenes.native import supervise_process
    from fede_runtime.permissions import information_access
    root = Path(__file__).resolve().parents[3]
    native.mkdir(parents=True, exist_ok=False)
    access = information_access(agent_profile="offline_data_engine")
    request = {"task": config["task"], "seed": case["execution_seed"], "source": program.read_text(),
        "max_steps": 5000, "capture_videos": True, "attempt_kind": "initial", "parent_attempt_id": None,
        "physical_episode_id": registration["physical_episode_id"],
        "program_bundle_hash": registration["bundle_hash"], "case_hash": registration["case_hash"],
        "protocol_hash": session.protocol_hash, "budget_hash": config["contract_hashes"]["budget"],
        "execution_role": registration.get("execution_role", "program_validation"),
        "agent_bundle_hash": config.get("agent_bundle_hash"),
        **{key: access[key] for key in ("agent_profile", "program_privilege", "prompt_privilege")},
        **config.get("worker_settings", {})}
    # Task/horizon/permissions are immutable even when endpoints are configured.
    protected = {"task", "seed", "source", "max_steps", "attempt_kind", "parent_attempt_id", "resume_from",
                 "agent_profile", "program_privilege", "prompt_privilege", "physical_episode_id",
                 "program_bundle_hash", "case_hash", "agent_bundle_hash", "protocol_hash", "budget_hash", "execution_role"}
    if protected & config.get("worker_settings", {}).keys():
        raise ValueError("worker_settings cannot override case/program/physical contracts")
    write_new(native / "launch_request.json", request)
    started = time.monotonic()
    interpreter = str(config.get("native_python", root / ".venv-aspire-paper/bin/python"))
    code, timed_out = supervise_process([interpreter, str(root / "tools/fede/aspire_native_worker.py"),
        "--request", str(native / "launch_request.json"), "--output", str(native)], output=native,
        deadline=started + timeout, log_name="native.log", cwd=root,
        env=dict(os.environ, PYTHONUNBUFFERED="1"))
    lifecycle = {"exit_code": code, "timed_out": timed_out, "wall_seconds": time.monotonic() - started}
    result_present = (native / "result.json").is_file()
    worker_result = None
    if result_present:
        try:
            worker_result = load(native / "result.json")
        except json.JSONDecodeError:
            pass
    result_readable = (isinstance(worker_result, dict) and type(worker_result.get("execution_complete")) is bool
                       and type(worker_result.get("steps_executed")) is int and worker_result["steps_executed"] >= 0
                       and "native_success" in worker_result)
    from fede.native_prefix import observed_aspire_prefix
    prefix = observed_aspire_prefix(native / "host/trajectory.jsonl", initial_tick=0) if not result_readable else None
    lower_bound = prefix["observed_action_count_lower_bound"] if prefix else None
    accounting = {"kind": "unknown" if lower_bound is None else "observed_lower_bound", "exact": False,
        "observed_lower_bound": lower_bound, "tick_domain": "environment_action_edge",
        "horizon_upper_bound": request["max_steps"], "unconfirmed_tail_possible": True,
        "durability": prefix["durability"] if prefix else None}
    supervisor = {"schema": "fede.aspire.authoritative_supervisor_receipt.v1",
        "classification": "environment_reliability_repair_not_agent_RSI_gain",
        "worker_result_missing": not result_present, "worker_result_unreadable": result_present and not result_readable,
        "authoritative_native_verdict_available": result_readable and worker_result.get("execution_complete") is True and type(worker_result.get("native_success")) is bool,
        "native_result_presence_checked_after_process_exit": True,
        "launch_request_sha256": digest((native / "launch_request.json").read_bytes()),
        "program_hash": digest(program.read_bytes()), "lifecycle": lifecycle,
        "observed_prefix": prefix, "native_action_accounting": accounting if not result_readable else None,
        **{key: request[key] for key in ("task", "seed", "agent_bundle_hash", "program_bundle_hash", "case_hash", "protocol_hash", "budget_hash", "physical_episode_id", "execution_role")}}
    write_new(native / "supervisor_receipt.json", supervisor)
    if not result_readable and respect_learning_budget:
        reserve = getattr(session, "_reserve_native_uncertainty", None)
        if reserve is not None:
            reserve(request["physical_episode_id"], accounting, execution_role=request["execution_role"])
    # If finalization fails here, the preceding independent supervisor receipt
    # still records what was observed and that the worker never committed result.
    write_new(native / "lifecycle.json", lifecycle)
    if not result_readable:
        projection = {"schema": "fede.aspire.supervisor_result.v1",
            "native_receipt_origin": "authoritative_supervisor_projection",
            "canonical_native_receipt_ref": "supervisor_result.json", "original_worker_result_path": "result.json",
            **{key: request[key] for key in ("task", "seed", "agent_bundle_hash", "program_bundle_hash", "case_hash", "protocol_hash", "budget_hash", "physical_episode_id", "execution_role")},
            "native_success": None, "execution_complete": False, "infrastructure_failure": True,
            "steps_executed": lower_bound, "program_hash": digest(program.read_bytes()), "lifecycle": lifecycle,
            "native_action_accounting": accounting, "worker_result_missing": not result_present,
            "worker_result_unreadable": result_present,
            "supervisor_receipt_sha256": digest((native / "supervisor_receipt.json").read_bytes()),
            "error": "worker watchdog" if timed_out else "worker exited without a committed native result"}
        write_new(native / "supervisor_result.json", projection)
        if not result_present:
            write_new(native / "result.json", projection)


def run_frozen_case(session: ProgramSession, revision_id: str, case: dict, output: Path,
                    *, physical_episode_id: str, repetition: int = 0,
                    execution_role: str = "production_collection", release_scope_path=None,
                    qualification_path=None, execution_runtime=None) -> dict:
    """Public adapter for collectors; it does not modify development matrices."""
    bundle = session.bundle(revision_id)
    session.verify_dependencies()
    if case not in session.config["cases"]:
        from fede.release_scope import validate_collection_case
        release = load(session.root / "releases" / (revision_id + ".json"))
        validate_collection_case(release, session.config, case, execution_role=execution_role,
                                 scope_path=release_scope_path, qualification_path=qualification_path)
    registration = {"physical_episode_id": physical_episode_id, "bundle_hash": bundle["bundle_hash"],
                    "case_hash": case["case_hash"], "repetition": repetition, "execution_role": execution_role}
    program = session.root / "programs" / revision_id / "program.py"
    if execution_runtime is not None:
        execution_runtime.register_work("native", physical_episode_id, Path(output),
            result_file="supervisor_receipt.json" if session.config["backend"] == "aspire_robosuite" else None)
        _run_scoped_case(session, case, program, Path(output), registration, execution_runtime,
                         respect_learning_budget=False)
    else:
        _run_case(session, case, program, Path(output), registration)
        from fede.storage_quota import raise_if_native_quota
        raise_if_native_quota(output)
    session.verify_dependencies()
    return load(native_result_path(Path(output)))
