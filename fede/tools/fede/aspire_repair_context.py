"""Read-only, provenance-checked failed source for the implementation stage.

These are repair inputs, not positive examples or verified skills. Only explicitly
selected public train representatives are considered. No session constructor,
state file, policy execution, proposal, hypothesis field, or heldout is used.
"""
from __future__ import annotations

import hashlib
import json
import re
import tomllib
from pathlib import Path

_REVISION = re.compile(r"r(\d{3,})_([0-9a-f]{12})")
_EPISODE = re.compile(r"td_[0-9a-f]{16}_ep\d{5,}")
_LATEST = {"latest_revision_first_seed", "latest_revision_last_seed"}
_PREVIOUS = {"previous_revision_first_seed", "previous_revision_last_seed"}
_RICH = "most_observation_rich_revision_seed_extreme"


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _file(root: Path, relative: str, *, optional: bool = False) -> Path | None:
    """Construct paths ourselves; reject symlinks at every level below the root."""
    path = root
    for part in Path(relative).parts:
        if part in {".", ".."} or Path(part).is_absolute():
            raise ValueError("invalid repair-context path component")
        path /= part
        if path.is_symlink():
            raise ValueError("symlink in repair-context source path")
    if not path.resolve().is_relative_to(root):
        raise ValueError("repair-context source escapes its explicit campaign root")
    if not path.exists() and optional:
        return None
    if not path.is_file():
        raise ValueError(f"required repair-context file is missing: {path}")
    return path


def _json_file(root: Path, relative: str) -> tuple[dict, bytes]:
    path = _file(root, relative)
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("repair-context record must be a JSON object")  # noqa: TRY004 - corrupt artifact
    return value, raw


def _same_path(value, expected: Path) -> bool:
    if not isinstance(value, str):
        return False
    path = Path(value)
    return path.is_absolute() and ".." not in path.parts and path.resolve() == expected


def _revision(root: Path, identity: str, max_source_chars: int) -> dict | None:
    registration = f"learning/revisions/{identity}.json"
    if _file(root, registration, optional=True) is None:
        return None  # An unregistered proposal cannot serve as evaluated repair material.
    row, raw = _json_file(root, registration)
    match = _REVISION.fullmatch(identity)
    revision_hash = row.get("revision_hash")
    if (row.get("revision_id") != identity or type(row.get("version")) is not int
            or row["version"] != int(match[1])
            or not isinstance(revision_hash, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", revision_hash)
            or revision_hash[7:19] != match[2] or not isinstance(row.get("task"), str)):
        raise ValueError("registered revision identity mismatch")
    source = row.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("registered source is empty or invalid")
    if row.get("source_hash") != _sha(source.encode()):
        raise ValueError("registered source hash mismatch")
    program_path = _file(root, f"revisions/{identity}/program.py")
    program = program_path.read_bytes()
    if program != (source + "\n").encode():
        raise ValueError("program does not match registered source")
    source_sha = _sha(program)
    provenance, provenance_raw = _json_file(root, f"revisions/{identity}/provenance.json")
    if provenance.get("source_sha256") != source_sha:
        raise ValueError("program provenance source hash mismatch")
    if len(source) + 1 > max_source_chars:
        raise ValueError("complete repair source exceeds max_source_chars; no truncation allowed")
    # revision_hash binds hypotheses too; do not read/recompute those fields here.
    return {"source": program.decode(), "source_sha256": source_sha,
            "registered_source_sha256": row["source_hash"], "revision_hash": revision_hash,
            "task": row["task"], "source_path": str(program_path),
            "registration_sha256": _sha(raw), "provenance_sha256": _sha(provenance_raw)}


def _receipt(root: Path, identity: str, seed: int, registered: dict) -> dict | None:
    relative = f"revisions/{identity}/train/seed_{seed:03d}"
    marker_path = _file(root, relative + "/session_record.json", optional=True)
    if marker_path is None:
        # Without a marker there is no local registration proof. Do not infer a
        # verdict from an unregistered result or traverse the entire episode store.
        return None
    marker, marker_raw = _json_file(root, relative + "/session_record.json")
    episode_id = marker.get("episode_id")
    if not isinstance(episode_id, str) or not _EPISODE.fullmatch(episode_id):
        raise ValueError("invalid registered episode identity")
    expected = {"task": registered["task"], "revision_id": identity,
                "revision_hash": registered["revision_hash"], "seed": seed,
                "partition": "train", "purpose": "evaluation", "attempt_kind": "initial",
                "parent_attempt_id": None}
    if any(marker.get(key) != value for key, value in expected.items()):
        raise ValueError("registered train episode identity or partition mismatch")
    complete, success = marker.get("execution_complete"), marker.get("success")
    if (type(marker.get("seed")) is not int or type(complete) is not bool
            or (type(success) is not bool and (complete or success is not None))):
        raise ValueError("registered train verdict must use strict boolean fields")
    ledger, ledger_raw = _json_file(root, f"learning/episodes/{episode_id}.json")
    if marker != ledger:
        raise ValueError("training marker does not match registered episode ledger")
    evidence = marker.get("evidence")
    directory = root / relative
    if not isinstance(evidence, dict) or not _same_path(evidence.get("path"), directory):
        raise ValueError("registered episode evidence path mismatch")
    result, result_raw = _json_file(root, relative + "/result.json")
    if evidence.get("result_sha256") != _sha(result_raw):
        raise ValueError("registered native result hash mismatch")
    result_identity = {"schema": "fede.aspire.paper-attempt.v1", "task": registered["task"],
                       "seed": seed, "probe": False, "program_hash": registered["source_sha256"]}
    # A launcher failure may precede the worker's identity receipt. Still verify
    # its registered bytes/verdict, and reject conflicting identity when supplied.
    for key, expected_value in result_identity.items():
        if (complete or key in result) and (
                type(result.get(key)) is not type(expected_value) or result.get(key) != expected_value):
            raise ValueError("native result program or episode identity mismatch")
    if result.get("execution_complete") is not complete or result.get("native_success") is not success:
        raise ValueError("native result and training ledger verdict disagree")
    if complete and result.get("infrastructure_failure") is not False:
        raise ValueError("completed train receipt claims an infrastructure failure")
    if (complete and marker.get("outcome") != ("first_success" if success else "complete_fail")):
        raise ValueError("completed train outcome mismatch")
    return {"seed": seed, "episode_id": episode_id, "success": success,
            "execution_complete": complete, "result_sha256": _sha(result_raw),
            "session_record_sha256": _sha(marker_raw), "ledger_sha256": _sha(ledger_raw)}


def _evidence_ids(root: Path, identity: str, representatives: list[dict], receipts: dict) -> list[str]:
    identities = []
    for row in representatives:
        seed = row.get("seed")
        if type(seed) is not int or not 101 <= seed <= 125:
            raise ValueError("temporal repair evidence must reference a train seed")
        directory = root / f"revisions/{identity}/train/seed_{seed:03d}"
        public_path = directory / "public_feedback.json"
        if not _same_path(row.get("source_path"), public_path):
            raise ValueError("temporal public source path mismatch")
        expected_id = hashlib.sha256(json.dumps(str(directory), ensure_ascii=False,
                                                sort_keys=True).encode()).hexdigest()[:16]
        if row.get("evidence_id") != expected_id:
            raise ValueError("temporal evidence ID does not match its source")
        hashes = row.get("source_hashes")
        if not isinstance(hashes, dict):
            raise ValueError("temporal evidence is missing source hashes")  # noqa: TRY004 - corrupt artifact
        for name in ("public_feedback.json", "result.json"):
            expected_path = directory / name
            matching = [digest for path, digest in hashes.items() if _same_path(path, expected_path)]
            path = _file(root, f"revisions/{identity}/train/seed_{seed:03d}/{name}")
            if not matching or any(value != _sha(path.read_bytes()) for value in matching):
                raise ValueError("temporal evidence source hash mismatch")
        if seed in receipts and receipts[seed]["execution_complete"]:
            identities.append(expected_id)
    return list(dict.fromkeys(identities))


def build_repair_targets(campaign_roots: list[Path], debug_evidence: dict, perception: dict,
                         *, max_source_chars: int = 30_000, max_targets: int = 2) -> list[dict]:
    """Return up to two complete failed programs for implementation-only repair.

    Roots are supplied by the runner, never by model output. Representatives must
    be the temporal pack's latest/previous/rich revisions under the same perception. Any
    registered contradiction is fatal. Unregistered/incomplete revisions are not
    repair candidates. Partially successful parents retain all successful-case
    constraints and remain repairable. This is a local evidence cross-check,
    not an audit of the entire session ledger; it deliberately never opens state.
    """
    if type(max_source_chars) is not int or max_source_chars <= 0:
        raise ValueError("max_source_chars must be a positive integer")
    if type(max_targets) is not int or max_targets not in (1, 2):
        raise ValueError("max_targets must be 1 or 2")
    if not isinstance(perception, dict) or not perception:
        raise ValueError("an explicit perception identity is required")
    roots = list(dict.fromkeys(Path(root).resolve() for root in campaign_roots))
    groups = {}
    for row in debug_evidence.get("evidence", []):
        if not isinstance(row, dict) or row.get("temporal_detail") is not True:
            continue
        if row.get("partition") != "train":
            raise ValueError("repair evidence must be train-only")
        reasons = row.get("selection_reasons", [])
        if not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons):
            raise ValueError("invalid temporal selection reasons")
        if not ((_LATEST | _PREVIOUS).intersection(reasons) or _RICH in reasons):
            continue
        campaign = row.get("campaign")
        if not isinstance(campaign, str) or not Path(campaign).is_absolute():
            raise ValueError("temporal campaign must be an explicit absolute root")
        root = Path(campaign).resolve()
        if root not in roots or ".." in Path(campaign).parts:
            raise ValueError("temporal campaign is not an allowed source root")
        identity = row.get("revision_id")
        if not isinstance(identity, str) or not _REVISION.fullmatch(identity):
            raise ValueError("invalid temporal revision identity")
        groups.setdefault((root, identity), []).append(row)
    # Latest is the current repair candidate; previous/rich are comparisons.
    # Sorting stays deterministic when a caller supplies more representatives.
    ordered = sorted(groups, key=lambda key: (
        0 if any(_LATEST.intersection(row["selection_reasons"]) for row in groups[key]) else
        1 if any(_PREVIOUS.intersection(row["selection_reasons"]) for row in groups[key]) else 2,
        -roots.index(key[0]), -int(_REVISION.fullmatch(key[1])[1])))
    targets = []
    for root, identity in ordered:
        config_path = _file(root, "config.toml")
        config = tomllib.loads(config_path.read_text())
        if config.get("perception") != perception:
            continue
        registered = _revision(root, identity, max_source_chars)
        if registered is None:
            continue
        configured_task = config.get("pilot", {}).get("task")
        if configured_task is not None and registered["task"] != configured_task:
            raise ValueError("registered revision task differs from campaign configuration")
        receipts = {}
        unsettled = False
        for seed in range(101, 126):
            receipt = _receipt(root, identity, seed, registered)
            if receipt is not None:
                receipts[seed] = receipt
            elif _file(root, f"revisions/{identity}/train/seed_{seed:03d}/result.json",
                       optional=True) is not None:
                unsettled = True  # Cannot label the revision zero-success with an unregistered result.
        complete = [row for row in receipts.values() if row["execution_complete"]]
        if not complete:
            continue
        evidence_ids = _evidence_ids(root, identity, groups[(root, identity)], receipts)
        if unsettled or not evidence_ids or all(row["success"] for row in complete):
            continue
        reasons = sorted({reason for row in groups[(root, identity)] for reason in row["selection_reasons"]
                          if reason in _LATEST | _PREVIOUS or reason == _RICH})
        targets.append({"campaign": str(root), "revision_id": identity,
                        "task": registered["task"],
                        "program": registered["source"], "source_path": registered["source_path"],
                        "source_sha256": registered["source_sha256"],
                        "registered_source_sha256": registered["registered_source_sha256"],
                        "revision_hash": registered["revision_hash"],
                        "registration_sha256": registered["registration_sha256"],
                        "provenance_sha256": registered["provenance_sha256"],
                        "evidence_ids": evidence_ids, "selection_reasons": reasons,
                        "perception": dict(perception),
                        "status": ("partially_successful_program_for_repair_not_validated_skill"
                                   if any(row["success"] for row in complete) else
                                   "failed_program_for_repair_not_validated_skill"),
                        "source_is_measurement_or_positive_example": False,
                        "training_summary": {"partition": "train",
                            "completed_train_attempts": len(complete),
                            "completed_train_successes": sum(row["success"] for row in complete),
                            "incomplete_train_attempts": len(receipts) - len(complete)},
                        "preserve_successful_seeds": [row["seed"] for row in complete if row["success"]],
                        "training_receipts": list(receipts.values())})
        if len(targets) == max_targets:
            break
    return targets


def build_static_failure_target(root: Path, perception: dict, *, max_source_chars: int = 30_000) -> dict:
    """Bind a registered source that stopped at public static validation.

    This is narrower than a training repair target: it accepts only the latest
    registered revision in a closed train-only campaign and its public
    ``generation/call_000/static_error.json`` record. No native episode, hidden
    state, provider reasoning, or success verdict is inferred.
    """
    root = Path(root).resolve()
    if not root.is_dir() or not (root / "stage1_snapshot.json").is_file():
        raise ValueError("static-failure repair requires a closed campaign root")
    snapshot = json.loads((root / "stage1_snapshot.json").read_text())
    if not str(snapshot.get("status", "")).startswith("closed") or snapshot.get("selection_or_test_started"):
        raise ValueError("static-failure repair requires a closed train-only campaign")
    candidates = [path.name for path in (root / "revisions").glob("r*_*")
                  if _REVISION.fullmatch(path.name) and (path / "program.py").is_file()]
    if not candidates:
        raise ValueError("static-failure campaign has no registered revision")
    identity = max(candidates, key=lambda value: int(_REVISION.fullmatch(value)[1]))
    registered = _revision(root, identity, max_source_chars)
    if registered is None:
        raise ValueError("static-failure revision is not registered")
    error_path = root / "generation" / "call_000" / "static_error.json"
    if not error_path.is_file():
        raise ValueError("static-failure revision lacks its public validator record")
    error = json.loads(error_path.read_text())
    if error.get("physical_execution_started") is not False:
        raise ValueError("static-failure record does not prove pre-dispatch validation")
    return {**registered, "program": registered["source"], "campaign": str(root), "revision_id": identity,
            "selection_reasons": ["latest_revision_first_seed"],
            "evidence_ids": ["static-error:" + _sha(error_path.read_bytes())[7:]],
            "static_error_path": str(error_path),
            "static_error_sha256": _sha(error_path.read_bytes()),
            "static_failure": True, "perception": dict(perception),
            "status": "static_contract_failure_for_repair_not_native_result",
            "source_is_measurement_or_positive_example": False,
            "training_summary": {"partition": "train", "completed_train_attempts": 0,
                                  "completed_train_successes": 0, "incomplete_train_attempts": 0},
            "training_receipts": []}
