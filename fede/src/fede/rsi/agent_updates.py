"""Typed, evidence-bound Agent patches and individually versioned Skills.

Applying a patch creates an under-test Agent. Only independently sealed paired
rounds can release it; a package-level gain never verifies each contained Skill.
"""
from __future__ import annotations

import copy
import difflib
import fcntl
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .round_archive import (
    RoundArchive,
    digest,
    native_fields,
    promotion_decision,
    read,
    snapshot_agent,
    validate_harness_patch,
    verify_agent,
    write_bytes_once,
    write_once,
)


def identifier(value):
    if (not isinstance(value, str) or not value or value in {".", ".."}
            or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in value)):
        raise ValueError("unsafe immutable update/Skill identifier")
    return value


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def evidence(archive, refs, *, destination=None):
    """Validate and optionally archive exact evidence bytes, including negatives."""
    root = Path(archive).resolve()
    if not isinstance(refs, list) or not refs:
        raise ValueError("nonempty hash-bound evidence references are required")
    result = []
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not ref.get("sha256"):
            raise ValueError("evidence reference requires path and sha256")
        path = Path(ref["path"])
        if not path.is_absolute():
            if ".." in path.parts:
                raise ValueError("evidence path escapes archive")
            path = root / path
        data = path.read_bytes()
        if digest(data) != ref["sha256"]:
            raise ValueError("evidence hash mismatch: " + str(path))
        row = {**ref, "resolved_path": str(path.resolve())}
        if destination is not None:
            blob = Path(destination) / ref["sha256"].removeprefix("sha256:")
            write_bytes_once(blob, data)
            row["archived_path"] = str(blob.resolve())
        result.append(row)
    return result


def _replace_source(path, data):
    """Atomic replacement preserving the executable entry's original mode."""
    path = Path(path)
    mode = stat.S_IMODE(path.stat().st_mode)
    descriptor, name = tempfile.mkstemp(prefix=".agent-update-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _update_directory(archive, update_id):
    return Path(archive).resolve() / "rsi_updates" / identifier(update_id)


def _source_state(workspace, parent, changes):
    workspace = Path(workspace).resolve()
    after = {row["path"]: digest(row["replacement_source"].encode()) for row in changes}
    for name, entry in parent["files"].items():
        path = workspace / name
        if not path.resolve().is_relative_to(workspace):
            raise ValueError("Agent patch cannot replace an external source symlink")
        actual = digest(path.read_bytes())
        if actual != entry["sha256"] and actual != after.get(name):
            raise ValueError("workspace changed outside this pending update: " + name)


def apply_harness_patch(archive, workspace, update_id, proposal):
    """Archive and apply a typed patch, resumable after any replaced file.

    ``source_round_id`` must name a complete archived round of the parent Agent.
    ``evidence_refs`` are objects with ``path`` and ``sha256``. A proposal may
    freeze ``promotion_policy`` before the candidate round starts.
    """
    directory = _update_directory(archive, update_id)
    workspace = Path(workspace).resolve()
    with locked(directory / ".lock"):
        if not isinstance(proposal, dict):
            raise ValueError("HarnessPatch must be a typed proposal")  # noqa: TRY004 - wire contract
        changes = proposal.get("files")
        if (not isinstance(changes, list) or not changes or any(not isinstance(row, dict)
                or not isinstance(row.get("path"), str) or not isinstance(row.get("replacement_source"), str)
                for row in changes)):
            raise ValueError("HarnessPatch requires typed source file changes")
        parent_revision = proposal.get("parent_agent_revision")
        if not isinstance(parent_revision, str) or not parent_revision.startswith("sha256:"):
            raise ValueError("HarnessPatch requires its complete parent Agent snapshot")
        parent = verify_agent(archive, parent_revision)
        if not proposal.get("source_round_id"):
            raise ValueError("HarnessPatch requires a complete parent source_round_id")
        rounds = RoundArchive(archive)
        source_seal = rounds.verify_seal(proposal["source_round_id"])
        source_manifest = read(rounds.directory(proposal["source_round_id"]) / "round_manifest.json")
        if source_seal["status"] != "complete" or source_manifest["agent_revision"] != parent_revision:
            raise ValueError("HarnessPatch source round is incomplete or belongs to another parent Agent")
        archived_evidence = evidence(archive, proposal.get("evidence_refs"), destination=directory / "evidence")
        if len({row.get("path") for row in changes}) != len(changes):
            raise ValueError("HarnessPatch repeats a source path")
        for row in changes:
            old = parent["files"].get(row.get("path"))
            if old is None or old["sha256"] != row.get("base_hash"):
                raise ValueError("HarnessPatch file is not bound to its complete parent snapshot")
            if digest(row.get("replacement_source", "").encode()) == old["sha256"]:
                raise ValueError("HarnessPatch must change executable source")
        _source_state(workspace, parent, changes)
        # Validate against archived parent bytes so a partially applied update
        # can resume without weakening the existing base-hash/type checker.
        parent_view = directory / "parent_validation"
        parent_directory = Path(archive) / "agent_revisions" / parent_revision.removeprefix("sha256:")
        for row in changes:
            old_bytes = (parent_directory / parent["files"][row["path"]]["blob"]).read_bytes()
            write_bytes_once(parent_view / row["path"], old_bytes)
        validate_harness_patch(proposal, parent_view)
        write_once(directory / "proposal.json", {"schema": "fede.harness_patch.proposal.v1", "proposal": proposal,
            "proposal_hash": digest(proposal), "evidence": archived_evidence,
            "source_round_seal_hash": digest(source_seal)})
        diffs = []
        for row in changes:
            before = (parent_view / row["path"]).read_bytes()
            after = row["replacement_source"].encode("utf-8")
            write_bytes_once(directory / "before" / row["path"], before)
            write_bytes_once(directory / "after" / row["path"], after)
            diffs.append("".join(difflib.unified_diff(before.decode().splitlines(True), after.decode().splitlines(True),
                fromfile="parent/" + row["path"], tofile="candidate/" + row["path"])))
        write_bytes_once(directory / "patch.diff", "".join(diffs).encode())
        if (directory / "applied_manifest.json").is_file():
            applied = read(directory / "applied_manifest.json")
            verify_agent(archive, applied["candidate_agent_revision"], workspace=workspace)
            return applied
        for row in changes:
            target = workspace / row["path"]
            data = row["replacement_source"].encode()
            if target.read_bytes() != data:
                _replace_source(target, data)
        candidate = snapshot_agent(archive, workspace, list(parent["files"]), copy.deepcopy(parent["configuration"]),
            parent_agent_revision=parent_revision,
            provenance={"update_id": update_id, "proposal_hash": digest(proposal), "source_round_id": proposal["source_round_id"]})
        applied = {"schema": "fede.harness_patch.applied.v1", "update_id": update_id,
            "parent_agent_revision": parent_revision, "candidate_agent_revision": candidate["agent_revision"],
            "proposal_hash": digest(proposal), "status": "under_test", "static_compile_passed": True,
            "physical_improvement_demonstrated": False, "promotion_policy": proposal.get("promotion_policy")}
        write_once(directory / "applied_manifest.json", applied)
        return applied


def decide_harness_update(archive, update_id, *, parent_round_id, candidate_round_id, policy):
    """Decide from complete sealed rounds, never from a hand-entered success rate."""
    directory = _update_directory(archive, update_id)
    with locked(directory / ".lock"):
        applied = read(directory / "applied_manifest.json")
        rounds = RoundArchive(archive)
        parent_seal, candidate_seal = rounds.verify_seal(parent_round_id), rounds.verify_seal(candidate_round_id)
        old = read(rounds.directory(parent_round_id) / "round_manifest.json")
        new = read(rounds.directory(candidate_round_id) / "round_manifest.json")
        if (old["agent_revision"] != applied["parent_agent_revision"]
                or new["agent_revision"] != applied["candidate_agent_revision"]
                or new.get("parent_round_id") != parent_round_id):
            raise ValueError("paired rounds do not execute the patch parent and candidate")
        parent_metrics = read(rounds.directory(parent_round_id) / "metrics.json")
        candidate_metrics = read(rounds.directory(candidate_round_id) / "metrics.json")
        decision = promotion_decision(parent_metrics, candidate_metrics, rounds.transitions(candidate_round_id), policy)
        if applied.get("promotion_policy") != policy:
            decision.update(decision="reject", M5_improvement_demonstrated=False)
            decision["reasons"].append("promotion_policy_not_frozen_before_candidate")
        if parent_seal["status"] != "complete" or candidate_seal["status"] != "complete":
            decision.update(decision="reject", M5_improvement_demonstrated=False)
            decision["reasons"].append("incomplete_research_round")
        document = {"schema": "fede.harness_patch.decision.v1", "update_id": update_id,
            "parent_round_id": parent_round_id, "candidate_round_id": candidate_round_id,
            "parent_round_seal_hash": digest(parent_seal), "candidate_round_seal_hash": digest(candidate_seal),
            "candidate_agent_revision": applied["candidate_agent_revision"], "policy": policy,
            "skill_promotion": "none; every Skill requires its own independent scoped validation",
            **decision}
        write_once(directory / "decision.json", document)
        return document


def rollback_harness_update(archive, workspace, update_id, *, reason):
    """Restore only bytes installed by this update; preserve user edits on drift."""
    if not isinstance(reason, str) or not reason:
        raise ValueError("rollback requires a recorded reason")
    directory = _update_directory(archive, update_id)
    with locked(directory / ".lock"):
        applied = read(directory / "applied_manifest.json")
        proposal = read(directory / "proposal.json")["proposal"]
        parent = verify_agent(archive, applied["parent_agent_revision"])
        _source_state(workspace, parent, proposal["files"])
        for row in proposal["files"]:
            target = Path(workspace) / row["path"]
            data = (directory / "before" / row["path"]).read_bytes()
            if target.read_bytes() != data:
                _replace_source(target, data)
        verify_agent(archive, applied["parent_agent_revision"], workspace=workspace)
        result = {"schema": "fede.harness_patch.rollback.v1", "update_id": update_id, "reason": reason,
                  "restored_agent_revision": applied["parent_agent_revision"],
                  "retained_candidate_agent_revision": applied["candidate_agent_revision"]}
        write_once(directory / "rollback.json", result)
        return result


class SkillRegistry:
    """Immutable Skill versions, scoped verification and append-only deployment."""

    def __init__(self, archive):
        self.archive = Path(archive).resolve()
        self.root = self.archive / "skills"
        self.root.mkdir(parents=True, exist_ok=True)

    def _directory(self, skill_id):
        return self.root / identifier(skill_id)

    def _events(self, skill_id):
        previous, result = None, []
        for path in sorted((self._directory(skill_id) / "events").glob("*.json")):
            row = read(path)
            event_hash = row.pop("event_hash")
            if row.get("parent_event_hash") != previous or digest(row) != event_hash:
                raise ValueError("Skill status history changed")
            row["event_hash"] = event_hash
            result.append(row)
            previous = event_hash
        return result

    def _event(self, skill_id, event):
        rows = self._events(skill_id)
        value = {"skill_id": skill_id, "sequence": len(rows),
                 "parent_event_hash": rows[-1]["event_hash"] if rows else None, **event}
        row = {**value, "event_hash": digest(value)}
        write_once(self._directory(skill_id) / "events" / f"{len(rows):06d}.json", row)
        return row

    def get(self, skill_id, version):
        value = read(self._directory(skill_id) / "versions" / f"{version:06d}.json")
        identity = {key: item for key, item in value.items() if key != "skill_hash"}
        if digest(identity) != value["skill_hash"]:
            raise ValueError("Skill implementation changed")
        status = "under_test"
        for row in self._events(skill_id):
            if row.get("version") == version and row.get("status"):
                status = row["status"]
        return {**value, "status": status}

    def register(self, skill_id, definition, *, evidence_refs, parent_version=None):
        directory = self._directory(skill_id)
        with locked(directory / ".lock"):
            required = {"kind", "scope", "implementation", "preconditions", "postconditions", "failure_exits",
                        "source_examples", "counterexamples"}
            if not required.issubset(definition) or definition["kind"] not in {"generation", "debug", "executable"}:
                raise ValueError("Skill requires typed implementation, scope, contracts and positive/negative provenance")
            existing = sorted((directory / "versions").glob("*.json"))
            if existing and parent_version is None:
                raise ValueError("new Skill version requires an explicit parent_version")
            parent = self.get(skill_id, parent_version) if parent_version is not None else None
            refs = evidence(self.archive, evidence_refs, destination=directory / "evidence")
            identity = {"schema": "fede.skill_revision.v1", "skill_id": skill_id, "version": len(existing) + 1,
                "parent_version": parent_version, "parent_skill_hash": parent["skill_hash"] if parent else None,
                "definition": copy.deepcopy(definition), "evidence_refs": refs}
            row = {**identity, "skill_hash": digest(identity)}
            write_once(directory / "versions" / f"{row['version']:06d}.json", row)
            self._event(skill_id, {"event": "register", "version": row["version"], "status": "under_test"})
            return self.get(skill_id, row["version"])

    def verify(self, skill_id, version, report_ref):
        directory = self._directory(skill_id)
        with locked(directory / ".lock"):
            skill = self.get(skill_id, version)
            if skill["status"] != "under_test":
                raise ValueError("only an under_test Skill may enter verification")
            refs = evidence(self.archive, [report_ref], destination=directory / "evidence")
            report = read(refs[0]["resolved_path"])
            if (report.get("validation_unit") != "individual_skill" or report.get("skill_id") != skill_id
                    or report.get("version") != version or report.get("skill_hash") != skill["skill_hash"]
                    or report.get("independent_validation") is not True or not report.get("independent_session_id")
                    or report.get("native_execution_verified") is not True or report.get("synthetic") is True
                    or report.get("scope") != skill["definition"]["scope"] or report.get("passed") is not True):
                raise ValueError("individual independent native Skill validation required; package gains cannot verify its members")
            native_refs = evidence(self.archive, report.get("evidence_refs"), destination=directory / "evidence")
            terminal_receipts = 0
            for ref in native_refs:
                try:
                    fields = native_fields(read(ref["resolved_path"]))
                except (ValueError, UnicodeError):
                    continue
                if (fields["native_terminal_confirmed"] is True and type(fields["native_action_count"]) is int
                        and fields["native_action_count"] > 0 and not fields["infrastructure_failure"]):
                    terminal_receipts += 1
            if not terminal_receipts:
                raise ValueError("Skill verification requires authoritative terminal native action evidence")
            self._event(skill_id, {"event": "verify", "version": version, "status": "verified_in_scope", "verification": refs})
            return self.get(skill_id, version)

    def transition(self, skill_id, version, status, *, reason, evidence_refs):
        if not reason:
            raise ValueError("Skill decision requires a reason")
        allowed = {"released": {"verified_in_scope"}, "rejected": {"under_test"},
                   "retired": {"under_test", "verified_in_scope", "released", "rejected"}}
        with locked(self._directory(skill_id) / ".lock"):
            skill = self.get(skill_id, version)
            if status not in allowed or skill["status"] not in allowed[status]:
                raise ValueError("invalid or unverified Skill lifecycle transition")
            refs = evidence(self.archive, evidence_refs, destination=self._directory(skill_id) / "evidence")
            self._event(skill_id, {"event": "release" if status == "released" else "decision", "version": version,
                "status": status, "reason": reason, "evidence_refs": refs,
                **({"active_version": version} if status == "released" else {})})
            return self.get(skill_id, version)

    def active(self, skill_id):
        active = None
        for row in self._events(skill_id):
            if "active_version" in row:
                active = row["active_version"]
        if active is not None and self.get(skill_id, active)["status"] != "released":
            return None
        return self.get(skill_id, active) if active is not None else None

    def record_usage(self, skill_id, version, report, *, evidence_refs):
        """Append usage/counterexample evidence without cloning an implementation."""
        with locked(self._directory(skill_id) / ".lock"):
            skill = self.get(skill_id, version)
            if report.get("skill_hash") != skill["skill_hash"] or report.get("rating") not in {
                    "useful", "wrong", "misleading", "not-applicable"}:
                raise ValueError("usage must bind an existing Skill revision and rating")
            refs = evidence(self.archive, evidence_refs, destination=self._directory(skill_id) / "evidence")
            return self._event(skill_id, {"event": "usage", "version": version,
                "report": copy.deepcopy(report), "evidence_refs": refs})

    def retrieve(self, *, failure_signature=None, task=None, robot=None,
                 embodiment=None, limit=8):
        """Return released skills as bounded in-context guidance.

        Retrieval is deliberately read-only and only considers versions whose
        lifecycle reached ``released``.  Scope values are treated as guards;
        an actor never receives a skill explicitly scoped to another task or
        embodiment.  Matching is a small deterministic token overlap over the
        failure signature and definition text, so a provider cannot alter
        retrieval order by returning non-canonical scores.
        """
        if type(limit) is not int or limit < 1:
            raise ValueError("skill retrieval limit must be positive")
        query = str(failure_signature or "").lower()
        query_tokens = {token for token in re.split(r"[^a-z0-9_.:-]+", query) if token}
        rows = []
        for directory in sorted(self.root.iterdir() if self.root.exists() else ()):
            if not directory.is_dir() or directory.name.startswith("."):
                continue
            try:
                active = self.active(directory.name)
            except (FileNotFoundError, ValueError):
                continue
            if not active or active.get("status") != "released":
                continue
            definition = active.get("definition", {})
            scope = definition.get("scope", {}) if isinstance(definition, dict) else {}
            if not isinstance(scope, dict):
                continue
            guards = {"task": task, "robot": robot, "embodiment": embodiment}
            if any(value is not None and scope.get(key) and value not in scope.get(key, ())
                       for key, value in guards.items()):
                continue
            searchable = " ".join(str(definition.get(key, ""))
                                  for key in ("failure_signature", "when_to_apply", "repair_strategy",
                                              "kind", "implementation", "preconditions"))
            tokens = {token for token in re.split(r"[^a-z0-9_.:-]+", searchable.lower()) if token}
            score = len(query_tokens & tokens)
            rows.append({"skill": active, "retrieval_score": score})
        rows.sort(key=lambda row: (-row["retrieval_score"], row["skill"]["skill_id"],
                                   row["skill"]["version"]))
        return rows[:limit]

    def retrieval_context(self, *, failure_signature=None, task=None, robot=None,
                          embodiment=None, limit=8):
        """Build a hashable prompt context without exposing lifecycle history."""
        entries = self.retrieve(failure_signature=failure_signature, task=task,
                                robot=robot, embodiment=embodiment, limit=limit)
        skills = []
        for row in entries:
            skill = row["skill"]
            definition = skill.get("definition", {})
            skills.append({
                "skill_id": skill["skill_id"],
                "version": skill["version"],
                "skill_hash": skill["skill_hash"],
                "scope": definition.get("scope", {}),
                "definition": copy.deepcopy(definition),
                "failure_signature": copy.deepcopy(definition.get("failure_signature") or definition.get("preconditions", "")),
                "when_to_apply": copy.deepcopy(definition.get("when_to_apply") or definition.get("preconditions", "")),
                "repair_strategy": copy.deepcopy(definition.get("repair_strategy") or definition.get("implementation", "")),
                "code_sketch": definition.get("code_sketch"),
                "retrieval_score": row["retrieval_score"],
            })
        return {"schema": "fede.skill_retrieval_context.v1", "skills": skills,
                "query": {"failure_signature": failure_signature, "task": task,
                           "robot": robot, "embodiment": embodiment},
                "library_hash": digest(skills)}

    def rollback(self, skill_id, version, *, reason, evidence_refs):
        with locked(self._directory(skill_id) / ".lock"):
            target = self.get(skill_id, version)
            if target["status"] != "released" or not reason:
                raise ValueError("Skill rollback requires a retained released version and reason")
            refs = evidence(self.archive, evidence_refs, destination=self._directory(skill_id) / "evidence")
            self._event(skill_id, {"event": "rollback", "version": version, "active_version": version,
                                   "reason": reason, "evidence_refs": refs})
            return self.active(skill_id)
