#!/usr/bin/env python3
"""A bounded, resumable FEDE TaskDebug pilot on one native ASPIRE task.

Learning and selection never read the sealed test directory. Programs come from
the configured real provider; the worker owns native execution and scoring.
"""
from __future__ import annotations

import argparse
import ast
import base64
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.providers.base import GenerationRequest, scrub_secrets
from fede.providers.factory import provider_from_config
from fede.rsi.task_debug import TaskDebugProtocol, TaskDebugSession
from fede_runtime.permissions import campaign_information_access
from tools.fede.aspire_common import ensure_key, validate_output
from tools.fede.aspire_development_history import load_previous_development
from tools.fede.aspire_information import OFFLINE_CONTRACT
from tools.fede.aspire_service_protocol import (
    GRASPING_PUBLIC_CONTRACT,
    check_unavailable_tool_references,
    configure_worker_tools,
    grasping_transition,
    grasping_url,
    optional_tool,
    repair_protocol_transition,
    same_tool_protocol,
    tool_protocol,
    verify_grasping_identity,
    worker_tool_settings,
)


def write_json(path, value):
    """Atomic internal records; callers never put credentials into these values.

    Do not regex-redact identifiers or paths: that corrupts immutable provenance.
    The configured provider handles credential-free requests and scrubbed raw IO.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(value):
    data = value if isinstance(value, bytes) else str(value).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def input_token_bound(messages):
    bound = 4096
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            bound += len(json.dumps(message, ensure_ascii=False).encode())
        elif isinstance(content, list):
            bound += sum(len(part.get("text", "").encode()) if part.get("type") == "text"
                         else 8192 for part in content)
    return bound


def check_required_public_tools(source, names):
    """Check direct call syntax only; runtime traces must establish actual use."""
    calls = {node.func.id for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    missing = sorted(set(names) - calls)
    if missing:
        raise ValueError("requested method lacks a direct public-tool call: " + ", ".join(missing))


def wilson_interval(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def event(root, kind, **values):
    with (root / "events.jsonl").open("a") as handle:
        handle.write(json.dumps(scrub_secrets({"event": kind, "unix_time": time.time(),
                                              **values}), ensure_ascii=False) + "\n")


def parse_proposal(text, *, verified_edits=False):
    """Accept a JSON proposal or a Python fence; preserve malformed responses."""
    import re

    candidate = text.strip()
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", candidate, re.DOTALL)
    for raw in [candidate, *blocks]:
        try:
            result = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if isinstance(result, dict):
            if verified_edits and ("edits" in result or result.get("implementation_status") == "needs_new_plan"):
                return result
            if not verified_edits and isinstance(result.get("program"), str):
                return result
    if verified_edits:
        raise ValueError("verified-edit mode requires a JSON edit proposal; full-program fallback is disabled")
    code = re.findall(r"```(?:python|py)\s*\n(.*?)```", candidate, re.DOTALL)
    if code:
        return {"program": "\n\n".join(code), "hypothesis": candidate.split("```", 1)[0],
                "structured_proposal_missing": True}
    raise ValueError("provider response contains neither a JSON program nor a Python code fence")


def configure_verified_edits(prompt, options, *, max_source_chars=30_000):
    """Bind optional edits to the runner's sole provenance-checked current source."""
    from tools.fede.aspire_program_edits import (
        build_function_change_contract,
        function_change_options,
    )

    required, preserved = function_change_options(options)
    if (required or preserved) and options.get("enabled") is not True:
        raise ValueError("function change requirements need repair_edits.enabled=true")
    if not options.get("enabled", False):
        return
    targets = prompt.get("repair_targets", [])
    current = prompt.get("current_repair_target", {})
    if (len(targets) != 1 or not current.get("source_sha256")
            or current["source_sha256"] != targets[0].get("source_sha256")
            or sha(targets[0].get("program", "")) != current["source_sha256"]):
        raise ValueError("verified edits require exactly one complete, verified current repair source")
    max_edits = options.get("max_edits", 12)
    allow_indented_blocks = options.get("allow_indented_blocks", False)
    fraction = options.get("max_replaced_fraction", 0.5)
    program_limit = options.get("max_program_chars", max_source_chars)
    if (type(max_edits) is not int or max_edits < 1 or type(allow_indented_blocks) is not bool
            or type(fraction) not in (int, float)
            or not 0 < fraction <= 1 or type(max_source_chars) is not int or max_source_chars < 1
            or type(program_limit) is not int or not 0 < program_limit <= max_source_chars):
        raise ValueError("invalid verified-edit limits")
    function_contract = build_function_change_contract(
        targets[0]["program"], source_sha256=current["source_sha256"],
        required_changed_functions=required, preserved_functions=preserved)
    prompt["verified_edit_contract"] = {
        "base_source_sha256": current["source_sha256"],
        "max_edits": max_edits, "max_replaced_fraction": fraction, "max_program_chars": program_limit,
        "matching": "Each nonempty old snippet must occur exactly once in the original source. "
                    "All edits match the original, not the result of earlier edits; spans cannot overlap. "
                    "Preserve the final newline of the complete artifact.",
        "output_size": "The complete edited artifact, including its final newline, must fit max_program_chars "
                       "so it remains available as complete repair source in the next round.",
        "scope": "Preserve bytes outside the selected spans. This verifies edit scope, not semantic correctness or physical success.",
    }
    if function_contract is not None:
        prompt["verified_edit_contract"].update(
            required_changed_functions=required, preserved_functions=preserved,
            function_change_contract=function_contract)
    if allow_indented_blocks:
        prompt["verified_edit_contract"]["allow_indented_blocks"] = True
        prompt["verified_edit_contract"]["matching"] += (
            " If an exact match is absent, a complete multiline Python statement block may match "
            "one unique whole-line source span by applying the same uniform positive or negative "
            "ASCII-space indentation shift to every nonblank old/new line. The old and replacement "
            "blocks must share the same baseline indentation; no line may lose non-space content. "
            "No string-literal changes, ambiguous matches or other whitespace normalization is allowed; "
            "the applied shift is recorded. "
            "A complete single physical line may also use the same uniform ASCII-space "
            "indent shift when old and new share one indentation baseline; it must match one "
            "whole source line and is recorded as uniform_indent_line. Prefer exact snippets "
            "with their original indentation.")
    prompt["required_output"].pop("program", None)
    prompt["required_output"].update({
        "base_source_sha256": current["source_sha256"],
        "edits": [{"old": "exact unique original snippet including whitespace",
                   "new": "replacement Python source", "reason": "public plan and evidence motivating this edit"}],
    })
    prompt["instructions"] += (
        " Return base_source_sha256 and localized edits instead of a complete program. "
        "Do not include a program field. Preserve unrelated code. If the public plan cannot be "
        "implemented within the edit limits, return implementation_status=needs_new_plan with the deficiency.")


def apply_verified_edit_proposal(proposal, prompt):
    from tools.fede.aspire_program_edits import apply_program_edits, function_change_options

    contract = prompt["verified_edit_contract"]
    required, preserved = function_change_options(contract)
    function_contract = contract.get("function_change_contract")
    if ((required or preserved) and function_contract is None
            or function_contract is not None and (
                not isinstance(function_contract, dict)
                or function_contract.get("required_changed_functions") != required
                or function_contract.get("preserved_functions") != preserved)):
        raise ValueError("function change requirements differ from the source-bound verified edit contract")
    if "program" in proposal:
        raise ValueError("verified-edit proposal must not include a full program")
    if proposal.get("base_source_sha256") != contract["base_source_sha256"]:
        raise ValueError("edit proposal base hash does not match the current repair target")
    application = apply_program_edits(
        prompt["repair_targets"][0]["program"], source_sha256=proposal["base_source_sha256"],
        edits=proposal.get("edits"), max_edits=contract["max_edits"],
        max_replaced_fraction=contract["max_replaced_fraction"],
        allow_indented_blocks=contract.get("allow_indented_blocks", False),
        function_change_contract=function_contract)
    if application["artifact_chars"] > contract["max_program_chars"]:
        raise ValueError("edited artifact exceeds max_program_chars; no revision registered")
    return {**proposal, "program": application["program"]}, application


def image_content(paths, *, max_images=6):
    parts, receipts = [], []
    for path in paths:
        path = Path(path)
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        data = path.read_bytes()
        if any(row["sha256"] == sha(data) for row in receipts):
            continue
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        parts.append({"type": "text", "text": f"Public camera frame: {path}"})
        parts.append({"type": "image_url", "image_url": {
            "url": f"data:{mime};base64," + base64.b64encode(data).decode()}})
        receipts.append({"path": str(path), "sha256": sha(data), "bytes": len(data)})
        if len(receipts) >= max_images:
            break
    return parts, receipts


def public_images(feedback, directory):
    """Only image paths explicitly published by the worker may reach the model."""
    paths = []
    items = feedback.get("images", [])
    if isinstance(items, dict):
        # A long execution must not consume the image budget with its first calls.
        # Terminal and initial views come first, then the most recent primitive views.
        keys = [key for key in ("after", "before") if key in items]
        keys += [key for key in reversed(items) if key not in keys]
        items = [items[key] for key in keys]
    for item in items:
        path = item.get("path") if isinstance(item, dict) else item
        if path:
            path = Path(path)
            if not path.is_absolute():
                path = Path(directory) / path
            paths.append(path)
    return paths


EXPERIMENT_ITERATION_RULES = (
    ("Distinguish a desired target state from the actions that establish it: filtering for a shared reachable "
    "handover pose does not transport the giver or preposition the receiver into that state."),
    ("When repeated failed trials execute the same physical-command prefix, change the action strategy or "
    "obtain a discriminating measurement. Adding a rejection gate is not evidence that a physical repair ran."),
    ("Identify the actual action change and the stage where it will be tested. Compare its public observations "
    "with the preceding attempt; preserve measured successes, not untested comments or intended behavior."),
    ("Separate intervention not executed, falsification condition not reached, and observed test outcome. "
    "Do not call an unexecuted strategy falsified or turn repeated failures into a certified cause."),
    ("Historical command-prefix equality concerns recorded commands and inputs only. It is not general "
    "physical equivalence, contact truth, a current-source diagnosis or proof of success."),
)
_MEMORY_ACTION_TOOLS = frozenset({
    "move_to_joints_both", "move_to_joints_arm0", "move_to_joints_arm1",
    "open_gripper_arm0", "open_gripper_arm1", "close_gripper_arm0", "close_gripper_arm1",
})


def compact_perception_history(history):
    """Deduplicate public identities without dropping campaign provenance."""
    identities, campaigns = {}, []
    for row in history:
        identity = {key: value for key, value in row.items() if key != "campaign"}
        reference = sha(json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        identities[reference] = identity
        campaigns.append({"campaign": row["campaign"], "identity_ref": reference})
    return {"schema": "fede.aspire.compact_perception_history.v1", "identities": identities,
            "campaigns": campaigns,
            "scope": "Each campaign maps to its complete historical public perception/pointing/grasping identity; not current-tool performance evidence."}


def load_experiment_memory(path, expected_sha256, *, project_root, campaign_roots, task):
    """Verify at most three explicit public train attempts; derive command facts only."""
    project_root = Path(project_root).resolve()
    roots = {Path(root).resolve() for root in campaign_roots}

    def resolve(value):
        if not isinstance(value, str) or not value or ".." in Path(value).parts:
            raise ValueError("invalid experiment-memory artifact path")
        file = Path(value)
        return (file if file.is_absolute() else project_root / file).resolve()

    def digest(value):
        if not isinstance(value, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value):
            raise ValueError("experiment memory requires SHA256 digests")
        return "sha256:" + value.removeprefix("sha256:")

    def canonical(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate experiment-memory JSON key")
            result[key] = value
        return result

    memory_path = resolve(str(path))
    with memory_path.open("rb") as stream:
        raw = stream.read(131073)
    if len(raw) > 131072 or sha(raw) != digest(expected_sha256):
        raise ValueError("experiment-memory manifest size or hash mismatch")
    manifest = json.loads(raw, object_pairs_hook=unique)
    if (not isinstance(manifest, dict) or set(manifest) != {"schema", "attempts"}
            or manifest["schema"] != "fede.aspire.experiment_memory_manifest.v1"
            or not isinstance(manifest["attempts"], list) or not 1 <= len(manifest["attempts"]) <= 3):
        raise ValueError("experiment-memory manifest requires one to three explicit attempts")
    rows, sequences, seen = [], [], set()
    for attempt in manifest["attempts"]:
        if not isinstance(attempt, dict) or set(attempt) != {"campaign", "revision_id", "seed", "source", "result", "public_feedback"}:
            raise ValueError("invalid experiment-memory attempt schema")
        root, identity, seed = resolve(attempt["campaign"]), attempt["revision_id"], attempt["seed"]
        if (root not in roots or not isinstance(identity, str) or not re.fullmatch(r"r\d{3,}_[0-9a-f]{12}", identity)
                or type(seed) is not int or seed not in range(101, 126)):
            raise ValueError("experiment memory requires allowed campaign and train revision/seed")
        key = (root, identity, seed)
        if key in seen:
            raise ValueError("duplicate experiment-memory attempt")
        seen.add(key)
        revision = root / "revisions" / identity
        directory = revision / "train" / f"seed_{seed:03d}"
        allowed = {"source": revision / "program.py", "result": directory / "result.json",
                   "public_feedback": directory / "public_feedback.json"}
        contents, refs = {}, {}
        for kind, expected in allowed.items():
            reference = attempt[kind]
            if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
                raise ValueError("experiment-memory reference requires path and SHA256")
            actual = resolve(reference["path"])
            # Resolve the supplied reference, but do not follow symlinks in the
            # constructed allowlist; an escape must fail before opening a file.
            if actual != expected or not actual.is_relative_to(root):
                raise ValueError("experiment-memory reference is not an allowed public train artifact")
            data = actual.read_bytes()
            if sha(data) != digest(reference["sha256"]):
                raise ValueError("experiment-memory referenced file hash mismatch")
            contents[kind], refs[kind] = data, {"path": str(actual), "sha256": sha(data)}
        result = json.loads(contents["result"], object_pairs_hook=unique)
        feedback = json.loads(contents["public_feedback"], object_pairs_hook=unique)
        if (not isinstance(result, dict) or result.get("schema") != "fede.aspire.paper-attempt.v1"
                or result.get("task") != task or type(result.get("seed")) is not int or result["seed"] != seed
                or result.get("probe") is not False or result.get("execution_complete") is not True
                or result.get("infrastructure_failure") is not False or type(result.get("native_success")) is not bool
                or result.get("program_hash") != refs["source"]["sha256"]):
            raise ValueError("experiment-memory result identity or completed native verdict mismatch")
        if not isinstance(feedback, dict) or not isinstance(feedback.get("calls"), list):
            raise ValueError("experiment-memory feedback lacks public calls")  # noqa: TRY004 - corrupt artifact
        actions = []
        for call in feedback["calls"]:
            if not isinstance(call, dict) or not isinstance(call.get("tool"), str):
                raise ValueError("invalid experiment-memory public call")  # noqa: TRY004 - corrupt artifact
            if call["tool"] in _MEMORY_ACTION_TOOLS:
                if "inputs" not in call:
                    raise ValueError("experiment-memory action is missing its input payload")
                actions.append({"tool": call["tool"], "inputs": call["inputs"]})
        encoded = [canonical(action) for action in actions]
        sequences.append(encoded)
        row = {"evidence_id": "experiment-attempt:" + sha(canonical(refs))[7:],
               "campaign": str(root), "revision_id": identity, "seed": seed, "partition": "train",
               "artifacts": refs, "native_success": result["native_success"],
               "execution_complete": True, "terminal_error": result.get("error"),
               "recorded_action_count": len(actions), "recorded_actions_sha256": sha(canonical(actions)),
               "role": "historical_comparison_only_not_an_edit_target",
               "hypothesis_verdict": "not_inferred_from_commands_or_native_failure"}
        if len(sequences) > 1:
            previous = sequences[-2]
            common = 0
            for left, right in zip(previous, encoded):
                if left != right:
                    break
                common += 1
            if not encoded:
                status = "no_physical_command_recorded"
            elif common == len(encoded):
                status = "same_prefix_stopped_earlier" if len(encoded) < len(previous) else "same_recorded_commands"
            elif common == len(previous):
                status = "same_prefix_then_additional_commands"
            else:
                status = "changed_command_recorded"
            row["comparison_to_previous_manifest_attempt"] = {
                "evidence_id": rows[-1]["evidence_id"], "exact_common_prefix_actions": common,
                "previous_action_count": len(previous), "status": status,
                "changed_or_additional_command_observed": bool(encoded) and common < len(encoded),
                "later_intervention_status": "not_observed_in_recorded_prefix" if common == len(encoded)
                    else "command_change_observed_without_semantic_or_physical_validation"}
        rows.append(row)
    body = {"schema": "fede.aspire.experiment_memory.v1", "evidence_id": "experiment-memory:" + sha(raw)[7:],
            "scope": "Historical public training attempts in explicitly declared manifest order, not current-source facts or editable repair targets.",
            "attempts": rows, "action_filter": {"tools": sorted(_MEMORY_ACTION_TOOLS), "fields": ["tool", "inputs"],
                "equality": "UTF-8 canonical JSON byte equality, sorted keys, compact separators, no nonfinite values",
                "excludes": "observations, predictions, inverse kinematics, timestamps, outputs and hidden dynamics"},
            "limitations": ["Only declared artifact hashes, source/result identity and completed train verdicts are verified; campaign ledgers are not reread.",
                            "Equal recorded commands do not establish physical equivalence or a verified cause.",
                            "A rejected target predicate does not show that transport or a new grasp strategy was executed.",
                            "No prior hypothesis is promoted to a fact; unexecuted interventions and unreached tests are not falsified."]}
    receipt = {"schema": "fede.aspire.experiment_memory_receipt.v1", "manifest_path": str(memory_path),
               "manifest_sha256": sha(raw), "attempt_count": len(rows), "evidence_id": body["evidence_id"],
               "references": [row["artifacts"] for row in rows], "private_or_heldout_read": False,
               "semantic_or_physical_equivalence_verified": False}
    return body, receipt


class Pilot:
    def __init__(self, output, config_path=None, *, test=False):
        self.root = validate_output(output, test=test)
        self.root.mkdir(parents=True, exist_ok=True)
        config_file = self.root / "config.toml"
        if config_file.exists():
            if config_path and Path(config_path).read_bytes() != config_file.read_bytes():
                raise ValueError("frozen configuration differs; use a new campaign directory")
        elif config_path:
            config_file.write_bytes(Path(config_path).read_bytes())
        else:
            raise ValueError("a new campaign requires --config")
        self.config = tomllib.loads(config_file.read_text())
        self.access = campaign_information_access(self.config)
        trial = self.config["pilot"]
        self.protocol = TaskDebugProtocol(
            task=trial["task"], max_revisions=trial["max_revisions"],
            max_episodes=trial["max_episodes"],
            max_provider_calls=self.config["budget"]["max_llm_calls"],
            model=self.config["generation"]["model"],
            backend_version=self.config["backend"]["aspire_commit"],
            **{key: self.config["budget"][key] for key in
               ("max_input_tokens", "max_output_tokens", "max_sim_steps", "max_wall_seconds")
               if key in self.config["budget"]},
        )
        self.session = TaskDebugSession(self.root / "learning", self.protocol)
        self.provider = None
        self.test_mode = test
        self.previous_roots = []
        self.previous_context = None
        if not (self.root / "manifest.json").exists():
            write_json(self.root / "manifest.json", {
                "schema": "fede.aspire.single_task.v1", "task": trial["task"],
                "information_access": self.access,
                "paper": "https://arxiv.org/html/2607.00272v2#A2.T6",
                "paper_reference": {"table": 6, "model": "Claude Opus 4.6",
                                    "successes": 92, "denominator": 100},
                "comparison_scope": "one task; different generator model and declared perception; not a method-only comparison",
                "perception": self.config.get("perception", {"backend": "original_sam3"}),
                "pointing": self.config.get("pointing", {"enabled": False}),
                "grasping": optional_tool(self.config, "grasping"),
                "stronger_aspire_models": {"Claude Opus 5.5": "100/100"},
                "partitions": {"train": list(range(101, 126)),
                               "selection": list(range(126, 151)), "test": list(range(1, 101))},
                "selection_is_extra_fede_budget": True,
                "test_feedback_to_learning": False,
                "configuration_sha256": sha(config_file.read_bytes()),
                "created_unix_time": time.time(), "status": "prepared",
                "episode_recovery_supported": False,
                "reset_revisions_are_new_physical_roots": True,
            })
        if read_json(self.root / "manifest.json")["configuration_sha256"] != sha(config_file.read_bytes()):
            raise ValueError("frozen configuration was modified")
        previous = self.config.get("development", {}).get("previous_campaign")
        if previous:
            record, roots, context = load_previous_development(self.root, previous)
            if context["task"] != self.protocol.task:
                raise ValueError("previous development belongs to another task")
            previous_config = tomllib.loads((Path(previous) / "config.toml").read_text())
            for key in ("aspire_commit", "robosuite_commit"):
                if previous_config["backend"][key] != self.config["backend"][key]:
                    raise ValueError("continuation changed the native benchmark version")
            if previous_config.get("perception") != self.config.get("perception"):
                reason = self.config.get("development", {}).get("perception_change_reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("a perception change requires its own comparison protocol")
                transition = {
                    "schema": "fede.aspire.perception-transition.v1",
                    "reason": reason,
                    "previous": previous_config.get("perception"),
                    "current": self.config.get("perception"),
                    "previous_costs_retained": True,
                    "previous_scores_pooled_with_current": False,
                    "native_environment_and_grader_changed": False,
                }
                transition_path = self.root / "perception_transition.json"
                if transition_path.exists() and read_json(transition_path) != transition:
                    raise ValueError("declared perception transition changed")
                write_json(transition_path, transition)
            grasp_transition = grasping_transition(self.config, previous_config)
            if grasp_transition is not None:
                transition_path = self.root / "grasping_transition.json"
                if transition_path.exists() and read_json(transition_path) != grasp_transition:
                    raise ValueError("declared grasping transition changed")
                write_json(transition_path, grasp_transition)
            path = self.root / "previous_development.json"
            if path.exists() and read_json(path) != record:
                raise ValueError("previous development evidence changed")
            write_json(path, record)
            receipt = self.session.settle_costs("previous_development:" + sha(record["previous_root"]),
                                                record["all_previous_costs"])
            if receipt["over_budget"]:
                raise ValueError("prior learning already exceeds the continuation budget")
            self.previous_roots, self.previous_context = roots, context
        self._recover_costs()

    def _settle_response(self, path):
        response = read_json(path)
        usage = response["usage"]
        if "raw" in response:
            raw_usage = response["raw"].get("usage", {})
            values = [raw_usage.get(primary, raw_usage.get(alternative)) for primary, alternative in
                      (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"))]
            if not all(type(value) is int and value >= 0 for value in values):
                request = read_json(path.parent / "request.json")
                usage = {"input_tokens": input_token_bound(request["messages"]),
                         "output_tokens": request["max_output_tokens"]}
                write_json(path.parent / "usage_estimate.json", {
                    "token_usage": "unknown: complete valid provider usage was not returned",
                    "response_sha256": sha(path.read_bytes()), "conservative_budget_charge": usage})
        return self.session.settle_costs("provider:" + str(path.relative_to(self.root)), {
            "input_tokens": int(usage["input_tokens"]),
            "output_tokens": int(usage["output_tokens"]),
            "wall_seconds": float(response["latency_s"]),
        })

    def _settle_probe(self):
        directory = self.root / "initial_observation"
        result = read_json(directory / "result.json")
        receipt = self.session.settle_costs("initial_public_observation", {
            "episodes": 1, "sim_steps": int(result.get("steps_executed", 0)),
            "wall_seconds": float(result.get("wall_duration_s", 0))})
        record = {"physical_episode_id": "probe_" + sha(str(directory.resolve()))[7:31],
                  "parent_attempt_id": None, "attempt_kind": "observation_probe", "seed": 101,
                  "partition": "train", "program_revision_id": None,
                  "included_in_policy_success_denominator": False,
                  "initial_state_hash": result.get("initial_state_hash"),
                  "result_sha256": sha((directory / "result.json").read_bytes())}
        path = directory / "physical_episode.json"
        if path.exists() and read_json(path) != record:
            raise ValueError("probe evidence changed")
        write_json(path, record)
        return receipt

    def _recover_costs(self):
        # Explicit development paths only. Recover a crash between response IO and accounting.
        responses = list((self.root / "generation").glob("call_*/response.json"))
        responses += list((self.root / "generation").glob("call_*/planning/response.json"))
        responses += list((self.root / "skill_verification").glob("*/generation/response.json"))
        for path in responses:
            self._settle_response(path)
        errors = list((self.root / "generation").glob("call_*/provider_error.json"))
        errors += list((self.root / "generation").glob("call_*/planning/provider_error.json"))
        errors += list((self.root / "skill_verification").glob("*/generation/provider_error.json"))
        for path in errors:
            error = read_json(path)
            self.session.settle_costs("provider_error:" + str(path.relative_to(self.root)),
                                      error["conservative_budget_charge"])
        requests = list((self.root / "generation").glob("call_*/request.json"))
        requests += list((self.root / "generation").glob("call_*/planning/request.json"))
        requests += list((self.root / "skill_verification").glob("*/generation/request.json"))
        interrupted = []
        for path in requests:
            request = read_json(path)
            accounting = request.get("metadata", {}).get("accounting")
            if accounting == "request-receipt-v2":
                self.session.settle_costs("provider_call:" + str(path.relative_to(self.root)),
                                          {"provider_calls": 1})
            if any((path.parent / name).exists() for name in ("response.json", "provider_error.json")):
                continue
            charge = {"input_tokens": input_token_bound(request["messages"]),
                      "output_tokens": request["max_output_tokens"],
                      "wall_seconds": self.config["generation"]["provider_timeout_s"]}
            if accounting != "request-receipt-v2":
                charge["provider_calls"] = 1  # Legacy dispatch identity is unknown; never undercount.
            interruption = {"type": "UnresolvedProviderInterruption", "request_sha256": sha(path.read_bytes()),
                "token_usage": "unknown: dispatch may have occurred without a response receipt",
                "conservative_budget_charge": charge,
                "automatic_retry_allowed": False,
                "legacy_call_charge_may_duplicate": accounting != "request-receipt-v2"}
            marker = path.parent / "provider_interruption.json"
            if marker.exists() and read_json(marker) != interruption:
                raise ValueError("interrupted provider request evidence changed")
            write_json(marker, interruption)
            self.session.settle_costs("provider_interruption:" + str(path.relative_to(self.root)), charge)
            interrupted.append(str(path))
        if interrupted:
            raise RuntimeError("unresolved provider requests require audit before continuation: " + ", ".join(interrupted))
        if (self.root / "initial_observation/result.json").exists():
            self._settle_probe()

    def _worker(self, request, directory):
        access = campaign_information_access(self.config)
        request = {**request, **{k: access[k] for k in ("agent_profile", "program_privilege", "prompt_privilege")},
            "tool_services": worker_tool_settings(self.config)}
        directory = Path(directory)
        result_file = directory / "result.json"
        if result_file.exists():
            old_request = read_json(directory / "launch_request.json")
            if old_request != request:
                raise ValueError("attempt path reused with different inputs")
            launcher_manifest = directory / "launcher_manifest.json"
            if launcher_manifest.exists():
                for item in read_json(launcher_manifest)["files"]:
                    path = directory / item["path"]
                    if not path.exists() or sha(path.read_bytes()) != "sha256:" + item["sha256"]:
                        raise ValueError("parent-owned launch evidence changed")
            return read_json(result_file)
        if directory.exists() and (directory / "launch_request.json").exists():
            raise RuntimeError(f"incomplete attempt must be audited before resuming: {directory}")
        if not request.get("probe"):
            self._verify_perception_identity()
            self._verify_pointing_identity()
            self._verify_grasping_identity()
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "launch_request.json", request)
        backend = self.config["backend"]
        command = [backend["python"], str(ROOT / "tools/fede/aspire_native_worker.py"),
                   "--request", str(directory / "launch_request.json"), "--output", str(directory)]
        env = dict(os.environ)
        env.update({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "EGL_PLATFORM": "device"})
        configure_worker_tools(request, env)
        started = time.monotonic()
        try:
            with (directory / "launcher.log").open("w") as log:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT,
                                           timeout=backend["timeout_s"], check=False)
            if result_file.exists():
                self._seal_launcher(directory)
                return read_json(result_file)
            result = {"native_success": False, "program_ok": False, "execution_complete": False,
                      "error": f"worker exited {completed.returncode} without a receipt"}
        except subprocess.TimeoutExpired:
            result = {"native_success": False, "program_ok": False, "execution_complete": False,
                      "error": "worker wall-time budget exhausted"}
        result.update(wall_duration_s=time.monotonic() - started, infrastructure_failure=True)
        write_json(result_file, result)
        self._seal_launcher(directory)
        return result

    @staticmethod
    def _seal_launcher(directory):
        # Parent-owned streams are only stable after subprocess.run and the log close.
        paths = [directory / name for name in ("launch_request.json", "launcher.log", "result.json")]
        write_json(directory / "launcher_manifest.json", {
            "schema": "fede.aspire.launcher-artifacts.v1",
            "files": [{"path": path.name, "size_bytes": path.stat().st_size,
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                      for path in paths if path.exists()]})

    def _runtime_integrity(self):
        """Pin code before the first physical trial; later trials must use it unchanged."""
        from tools.fede.aspire_program_edits import function_change_options
        from tools.fede.aspire_retention_contract import enabled as retention_contract_enabled

        edit_options = self.config.get("repair_edits", {})
        required, preserved = function_change_options(edit_options)
        if (required or preserved) and edit_options.get("enabled") is not True:
            raise ValueError("function change requirements need repair_edits.enabled=true")
        paths = [Path(__file__), ROOT / "tools/fede/aspire_native_worker.py",
                 ROOT / "tools/fede/aspire_information.py", ROOT / "src/fede_runtime/permissions.py",
                 ROOT / "src/fede/rsi/task_debug.py",
                 ROOT / "src/fede_runtime/safe_numpy.py", ROOT / "src/fede_runtime/numeric_policy.py",
                 ROOT / "src/fede/providers/openai_compatible.py",
                 ROOT / "tools/fede/aspire_development_history.py",
                 ROOT / "tools/fede/aspire_service_protocol.py",
                 ROOT / "tools/fede/aspire_debug_evidence.py",
                 Path(self.config["backend"]["public_api_document"]),
                 ROOT / "docs/aspire_handover_task_prompt.txt"]
        if self.config.get("planning", {}).get("enabled"):
            paths.append(ROOT / "tools/fede/aspire_staged_generation.py")
        if self.config.get("feedback", {}).get("temporal"):
            paths.append(ROOT / "tools/fede/aspire_temporal_evidence.py")
        if self.config.get("feedback", {}).get("repair_source"):
            paths.append(ROOT / "tools/fede/aspire_repair_context.py")
        review = self.config.get("feedback", {})
        for option in ("compact_perception_history", "experiment_memory_include_current", "compact_projection_rows"):
            if option in review and type(review[option]) is not bool:
                raise ValueError(f"feedback.{option} must be boolean")
        if review.get("compact_projection_rows") and review.get("temporal") is not True:
            raise ValueError("feedback.compact_projection_rows requires feedback.temporal=true")
        if review.get("experiment_memory_include_current") and not review.get("experiment_memory_path"):
            raise ValueError("current experiment memory requires an explicit bootstrap manifest")
        if review.get("public_review_policy", "required") not in ("required", "matching_source_only"):
            raise ValueError("public review policy must be required or matching_source_only")
        if "public_review_path" in review or "public_review_sha256" in review or "public_review_policy" in review:
            review_path, review_sha = review.get("public_review_path"), review.get("public_review_sha256")
            if not isinstance(review_path, str) or not review_path or not isinstance(review_sha, str):
                raise ValueError("public review requires an explicit path and SHA256")
            review_path = Path(review_path)
            if not review_path.is_absolute() or sha(review_path.read_bytes()) != "sha256:" + review_sha.removeprefix("sha256:"):
                raise ValueError("public review path or content hash differs from configuration")
            paths.extend([ROOT / "tools/fede/aspire_public_review.py", review_path])
        if "experiment_memory_path" in review or "experiment_memory_sha256" in review:
            memory_path, memory_sha = review.get("experiment_memory_path"), review.get("experiment_memory_sha256")
            if not isinstance(memory_path, str) or not memory_path or not isinstance(memory_sha, str):
                raise ValueError("experiment memory requires an explicit path and SHA256")
            memory_path = Path(memory_path)
            if (not memory_path.is_absolute()
                    or sha(memory_path.read_bytes()) != "sha256:" + memory_sha.removeprefix("sha256:")):
                raise ValueError("experiment-memory path or content hash differs from configuration")
            paths.append(memory_path)
        if self.config.get("feedback", {}).get("conservative_fingerprint"):
            paths.append(ROOT / "tools/fede/aspire_policy_fingerprint.py")
        if self.config.get("repair_edits", {}).get("enabled"):
            paths.append(ROOT / "tools/fede/aspire_program_edits.py")
        if retention_contract_enabled(self.config.get("method")):
            paths.append(ROOT / "tools/fede/aspire_retention_contract.py")
        if self.config.get("perception", {}).get("service_script"):
            paths.append(Path(self.config["perception"]["service_script"]))
        if self.config.get("pointing", {}).get("enabled"):
            paths.append(Path(self.config["pointing"]["service_script"]))
        if optional_tool(self.config, "grasping")["enabled"]:
            paths.append(Path(self.config["grasping"]["service_script"]))
        paper = ROOT / "renference/code/ASPIRE-paper"
        paths.extend(paper / relative for relative in (
            "aspire/sim/cap/envs/simulators/robosuite_handover.py",
            "aspire/sim/cap/integrations/franka/control_reduced_skill_library.py",
            "aspire/sim/cap/integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json",
            "aspire/sim/cap/third_party/robosuite/robosuite/environments/manipulation/two_arm_handover.py",
        ))
        values = {str(path): sha(path.read_bytes()) for path in paths}
        path = self.root / "runtime_manifest.json"
        if path.exists():
            if read_json(path) != values:
                raise ValueError("runtime changed after the first trial; preserve this campaign and start a new one")
        else:
            write_json(path, values)

    def _task_prompt(self):
        return (ROOT / "docs/aspire_handover_task_prompt.txt").read_text()

    def _service_capabilities(self):
        perception = self.config.get("perception", {})
        segmentation = perception.get("variant", "original SAM3")
        pointing = optional_tool(self.config, "pointing")
        grasping = optional_tool(self.config, "grasping")
        pointing_enabled, grasping_enabled = pointing["enabled"], grasping["enabled"]
        required_services = [f"{segmentation} text/point segmentation", "PyRoki inverse kinematics"]
        if pointing_enabled:
            required_services.append(f"{pointing['variant']} semantic image pointing")
        if grasping_enabled:
            required_services.append(f"{grasping['variant']} camera-frame grasp proposals")
        unavailable = ([] if pointing_enabled else ["point_prompt_molmo"])
        unavailable += [] if grasping_enabled else ["plan_grasp"]
        return {
            "required_services": required_services,
            "segmentation_backend": perception.get("backend", "original_sam3"),
            "pointing_backend": pointing.get("variant") if pointing_enabled else "unavailable",
            "grasping_backend": grasping.get("variant") if grasping_enabled else "unavailable",
            "grasping_contract": GRASPING_PUBLIC_CONTRACT if grasping_enabled else None,
            "text_prompt_guidance": (
                "LiteText-L-16 has a 16-token text context. Use short noun phrases such as "
                "'hammer' or 'hammer handle'; do not rely on long referring descriptions."
                if perception.get("backend") == "sam3-litetext" else
                "Use the documented segmentation prompt format."),
            "compatibility_names": "segment_sam3_text_prompt and segment_sam3_point_prompt "
                                   "retain their API names but use the declared segmentation backend.",
            "unavailable_functions": unavailable,
            "instruction": ((
                           "point_prompt_molmo is available through the declared pointing backend. "
                           "It returns a dictionary keyed by the query, containing image pixel (x,y), "
                           "or (None,None) when no point is found. A point is a model estimate, not a "
                           "validated grasp or object pose. Use the same fresh image/depth calibration "
                           "when deprojecting or passing a point to segmentation. "
                           ) if pointing_enabled else (
                           "Pointing is unavailable; do not call point_prompt_molmo. ")) +
                           (("plan_grasp is available through the declared grasping backend; its proposals "
                             "are model estimates, not verified physical grasps. Follow grasping_contract. ")
                            if grasping_enabled else "Grasping is unavailable; do not call plan_grasp. ") +
                           "Use RGB-D, the declared segmentation backend, public geometry helpers and PyRoki. "
                           "Actual callable names must follow the public API reference, even "
                           "when the original task description uses older generic names. "
                           "The explicit numeric capability list overrides unsupported names "
                           "in historical upstream examples (for example np.random). "
                           "This capability restriction is a disclosed comparison difference.",
        }

    def _service_preflight(self):
        """Stop before a model call if a required native tool service is absent."""
        checks = []
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        services = [("pyroki", 8116, "/ik"), ("sam3", 8114, "/segment")]
        if self.config.get("pointing", {}).get("enabled"):
            services.append(("pointing", 8122, "/v1/chat/completions"))
        grasping_origin = grasping_url(self.config)
        if grasping_origin:
            services.append(("grasping", int(grasping_origin.rsplit(":", 1)[1]), "/plan"))
        for name, port, route in services:
            check = {"service": name, "port": port, "required_route": route}
            try:
                with opener.open(f"http://127.0.0.1:{port}/openapi.json", timeout=5) as response:
                    spec = json.load(response)
                check["ready"] = isinstance(spec, dict) and route in spec.get("paths", {})
            except (OSError, ValueError) as exc:
                check.update(ready=False, error_type=type(exc).__name__)
            checks.append(check)
        write_json(self.root / "service_preflight.json", {
            "unix_time": time.time(), "checks": checks,
            "scope": "HTTP API readiness only; semantic smoke results are separate"})
        if not all(row["ready"] for row in checks):
            missing = ", ".join(row["service"] for row in checks if not row["ready"])
            raise RuntimeError(f"required native services unavailable before generation: {missing}")
        self._verify_perception_identity()
        self._verify_pointing_identity()
        self._verify_grasping_identity()

    def _method_requirements(self):
        method = self.config.get("method")
        if method is None:
            return None
        from tools.fede.aspire_native_worker import PUBLIC_FUNCTIONS
        from tools.fede.aspire_retention_contract import contract_spec, enabled
        from tools.fede.aspire_staged_generation import validate_required_public_tool_stages

        if not isinstance(method, dict) or not isinstance(method.get("name"), str) or not method["name"].strip():
            raise ValueError("method needs a nonempty name")
        requirements = method.get("requirements")
        required = method.get("required_public_tools")
        if (not isinstance(requirements, list) or not requirements
                or any(not isinstance(value, str) or not value.strip() for value in requirements)):
            raise ValueError("method.requirements must be nonempty strings")
        if (not isinstance(required, list) or not required
                or any(not isinstance(value, str) or value not in PUBLIC_FUNCTIONS for value in required)):
            raise ValueError("method.required_public_tools must name public functions")
        unavailable = set(required) & set(self._service_capabilities()["unavailable_functions"])
        if unavailable:
            raise ValueError("requested method needs unavailable tools: " + ", ".join(sorted(unavailable)))
        stages = {}
        if "required_public_tool_stages" in method:
            stages["required_public_tool_stages"] = validate_required_public_tool_stages(
                method["required_public_tool_stages"], required)
        if enabled(method):
            stages["retention_contract"] = contract_spec()
        return {"name": method["name"], "requirements": list(requirements),
                "required_public_tools": list(dict.fromkeys(required)),
                **stages,
                "status": "requested experimental method, not validated behavior",
                "static_tool_check_scope": "direct-call syntax only; actual invocation and observation timing require public execution evidence"}

    def _verify_perception_identity(self):
        expected = self.config.get("perception")
        if not expected:
            return
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8114/metadata", timeout=5) as response:
            actual = json.load(response)
        keys = ("backend", "variant", "model_repository", "model_revision", "model_filename",
                "source_commit", "checkpoint_sha256", "fully_loaded")
        identity = {key: actual.get(key) for key in keys}
        identity.update({key: actual[key] for key in
                         ("inference", "adapter_sha256", "runtime_packages", "checkpoint_hash_kind")
                         if key in actual})
        for key in keys[:6]:
            if identity[key] != expected[key]:
                raise ValueError(f"segmentation service identity differs from frozen config: {key}")
        checksum = identity["checkpoint_sha256"]
        if expected.get("checkpoint_sha256") and expected["checkpoint_sha256"] != checksum:
            raise ValueError("segmentation checkpoint does not match the registered manifest")
        if (identity.get("adapter_sha256") and expected.get("service_script")
                and identity["adapter_sha256"] != sha(Path(expected["service_script"]).read_bytes())[7:]):
            raise ValueError("running segmentation adapter differs from the pinned source")
        if (not isinstance(checksum, str) or len(checksum) != 64
                or any(char not in "0123456789abcdef" for char in checksum)
                or identity["fully_loaded"] is not True):
            raise ValueError("segmentation service lacks complete verified weights")
        path = self.root / "perception_identity.json"
        if path.exists():
            if read_json(path) != identity:
                raise ValueError("segmentation checkpoint changed during this campaign")
        else:
            write_json(path, identity)
    def _verify_pointing_identity(self):
        expected = self.config.get("pointing", {})
        if expected.get("enabled") is not True:
            return
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8122/metadata", timeout=5) as response:
            actual = json.load(response)
        keys = ("backend", "variant", "model_repository", "model_revision", "checkpoint_sha256")
        for key in keys:
            if actual.get(key) != expected.get(key) or not actual.get(key):
                raise ValueError(f"pointing service identity differs from frozen config: {key}")
        checksum = actual["checkpoint_sha256"]
        if (actual.get("fully_loaded") is not True or not isinstance(checksum, str)
                or len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum)):
            raise ValueError("pointing service lacks complete verified weights")
        if actual.get("adapter_sha256") != sha(Path(expected["service_script"]).read_bytes())[7:]:
            raise ValueError("running pointing adapter differs from the pinned source")
        identity = {key: actual.get(key) for key in (*keys, "fully_loaded", "adapter_sha256",
                    "inference", "runtime_packages", "checkpoint_hash_kind")}
        path = self.root / "pointing_identity.json"
        if path.exists():
            if read_json(path) != identity:
                raise ValueError("pointing service changed during this campaign")
        else:
            write_json(path, identity)

    def _verify_grasping_identity(self):
        origin = grasping_url(self.config)
        if origin is None:
            return
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(origin + "/metadata", timeout=5) as response:
            actual = json.load(response)
        identity = verify_grasping_identity(self.config["grasping"], actual)
        path = self.root / "grasping_identity.json"
        if path.exists():
            if read_json(path) != identity:
                raise ValueError("grasping service changed during this campaign")
        else:
            write_json(path, identity)

    def _config_for_root(self, root):
        return (self.config if Path(root).resolve() == self.root.resolve() else
                tomllib.loads((Path(root) / "config.toml").read_text()))

    def _repair_compatible_roots(self):
        return [root for root in [*getattr(self, "previous_roots", []), self.root]
                if repair_protocol_transition(self.config, self._config_for_root(root)) is not False]

    def _static_failure_repair_target(self, max_source_chars):
        """Use the latest registered source's own validator record, never call_000.

        Current rejected revisions can be repaired within this bounded campaign.
        The parent is considered only before the current campaign has a revision.
        A latest revision with native feedback falls through to normal selection.
        """
        from tools.fede.aspire_repair_context import _file, _json_file, _revision

        root = self.root.resolve()
        identity = self.session.latest_revision_id
        if identity is None:
            previous = self.config.get("development", {}).get("previous_campaign")
            if not previous:
                return None
            compatible = [path.resolve() for path in self._repair_compatible_roots()
                          if path.resolve() != self.root.resolve()]
            if Path(previous).resolve() not in compatible:
                raise ValueError("static repair parent is outside compatible campaign roots")
            # A continuation may have a closed parent with only a zero-revision
            # failed generation. Walk the immutable ancestry to the nearest
            # registered static-failure revision instead of dropping the target.
            selected = None
            for candidate in reversed(compatible):
                snapshot, _ = _json_file(candidate, "stage1_snapshot.json")
                if (not str(snapshot.get("status", "")).startswith("closed")
                        or snapshot.get("selection_or_test_started")):
                    raise ValueError("static repair parent must be closed and train-only")
                identities = sorted(
                    (path.stem for path in (candidate / "learning/revisions").glob("r*_*.json")
                     if re.fullmatch(r"r\d{3,}_[0-9a-f]{12}", path.stem)),
                    key=lambda value: int(value.split("_", 1)[0][1:]), reverse=True)
                if identities:
                    # A root with a latest native-feedback revision is the
                    # deliberate boundary: do not resurrect an older static
                    # error from that same campaign. Empty failed parents are
                    # skipped so a registered static ancestor can be repaired.
                    latest = identities[0]
                    if (candidate / f"revisions/{latest}/static_error.json").is_file():
                        selected = (candidate, latest)
                        break
                    return None
            if selected is None:
                return None
            root, identity = selected
        row, _ = _json_file(root, f"learning/revisions/{identity}.json")
        validation = row.get("hypothesis", {}).get("static_validation", {})
        error_path = _file(root, f"revisions/{identity}/static_error.json", optional=True)
        if error_path is None:
            if validation.get("passed") is False:
                raise ValueError("registered static rejection is missing its revision error")
            return None
        registered = _revision(root, identity, max_source_chars)
        if registered is None or registered["task"] != self.protocol.task:
            raise ValueError("static repair revision task or registration mismatch")
        if root == self.root.resolve():
            current = self.session.get_revision(identity)
            if current.as_dict() != row:
                raise ValueError("static repair registration differs from current session ledger")
        provenance, _ = _json_file(root, f"revisions/{identity}/provenance.json")
        generation = provenance.get("generation")
        if (not isinstance(generation, str) or not Path(generation).is_absolute()
                or ".." in Path(generation).parts
                or Path(generation).parent.resolve() != root / "generation"
                or not re.fullmatch(r"call_\d{3,}", Path(generation).name)):
            raise ValueError("static repair generation provenance is not a campaign call")
        relative = f"generation/{Path(generation).name}/static_error.json"
        error, error_raw = _json_file(root, relative)
        if (error_path.read_bytes() != error_raw or error.get("physical_execution_started") is not False
                or validation.get("passed") is not False or validation.get("error") != error):
            raise ValueError("static repair error is not bound to this registered source")
        contract_error = error if error.get("type") == "RetentionContractRejected" else error.get("retention_contract_error")
        if contract_error is not None:
            receipt, receipt_raw = _json_file(root,
                f"generation/{Path(generation).name}/retention_contract_receipt.json")
            revision_receipt = _file(root, f"revisions/{identity}/retention_contract_receipt.json")
            if (sha(receipt_raw) != contract_error.get("receipt_sha256")
                    or revision_receipt.read_bytes() != receipt_raw or receipt.get("passed") is not False
                    or receipt.get("source_artifact_sha256") != registered["source_sha256"]
                    or receipt.get("source_sha256") != row.get("source_hash")):
                raise ValueError("static repair retention receipt identity mismatch")
        proposal, _ = _json_file(root, f"revisions/{identity}/proposal.json")
        if proposal != row.get("hypothesis") or proposal.get("program") != row.get("source"):
            raise ValueError("static repair proposal does not match registered source/error")
        generation_proposal, _ = _json_file(root, f"generation/{Path(generation).name}/proposal.json")
        if generation_proposal.get("program") != row.get("source"):
            raise ValueError("static repair generation program differs from registered source")
        if (any((root / f"revisions/{identity}/train").glob("seed_*/*"))
                or (root / f"revisions/{identity}/selection").exists()
                or (root / f"revisions/{identity}/test").exists()):
            raise ValueError("static repair revision unexpectedly has physical attempt artifacts")
        for path in (root / "learning/episodes").glob("*.json"):
            episode, _ = _json_file(root, "learning/episodes/" + path.name)
            if episode.get("revision_id") == identity:
                raise ValueError("static repair revision already has a registered physical episode")
        return {**registered, "program": registered["source"], "campaign": str(root),
            "revision_id": identity, "selection_reasons": ["latest_revision_first_seed"],
            "evidence_ids": ["static-error:" + sha(error_raw)[7:]],
            "static_error_path": str(root / relative), "static_error_sha256": sha(error_raw),
            "static_failure": True, "perception": self.config.get("perception"),
            "status": "static_contract_failure_for_repair_not_native_result",
            "source_is_measurement_or_positive_example": False,
            "training_summary": {"partition": "train", "completed_train_attempts": 0,
                "completed_train_successes": 0, "incomplete_train_attempts": 0},
            "training_receipts": []}

    def probe(self):
        self._runtime_integrity()
        directory = self.root / "initial_observation"
        request = {"task": self.protocol.task, "seed": 101, "source": "", "probe": True,
                   **self.config["execution"]}
        completed = (directory / "result.json").exists()
        if not completed and self.session.remaining_budget("episodes") < 1:
            raise ValueError("physical episode budget exhausted")
        result = self._worker(request, directory)
        self._settle_probe()
        event(self.root, "probe", result=result)
        return result

    def _public_evidence(self):
        roots = [*getattr(self, "previous_roots", []), self.root]
        if self.config.get("feedback", {}).get("temporal"):
            from tools.fede.aspire_temporal_evidence import build_debug_evidence

            matching_roots = self._repair_compatible_roots()
            max_chars = self.config.get("feedback", {}).get("max_chars", 60000)
            if type(max_chars) is not int or max_chars < 1:
                raise ValueError("feedback.max_chars must be a positive integer")
            options = {"max_chars": max_chars, "temporal_campaign_roots": matching_roots}
            if "representative_mode" in self.config.get("feedback", {}):
                options["representative_mode"] = self.config["feedback"]["representative_mode"]
            if "compact_projection_rows" in self.config.get("feedback", {}):
                options["compact_projection_rows"] = self.config["feedback"]["compact_projection_rows"]
            evidence = build_debug_evidence(roots, **options)
        else:
            from tools.fede.aspire_debug_evidence import build_debug_evidence
            max_chars = 60000
            evidence = build_debug_evidence(roots, max_chars=60000)
        protocol_records = {str(Path(root).resolve()): self._config_for_root(root) for root in roots}
        protocols = {}
        protocol_refs = {}
        for campaign, config in protocol_records.items():
            protocol = tool_protocol(config)
            identity = sha(json.dumps(protocol, ensure_ascii=False, sort_keys=True))
            protocols[identity] = protocol
            protocol_refs[campaign] = identity
        evidence["tool_protocols"] = protocols
        evidence["tool_protocol_history"] = [
            {"campaign": campaign, "tool_protocol_ref": protocol_refs[campaign],
             "current_protocol": same_tool_protocol(self.config, config)}
            for campaign, config in protocol_records.items()]
        evidence["tool_protocol_transitions"] = {}
        for row in evidence.get("evidence", []):
            if row.get("campaign") in protocol_records:
                config = protocol_records[row["campaign"]]
                row["source_tool_protocol_ref"] = protocol_refs[row["campaign"]]
                transition = repair_protocol_transition(self.config, config)
                if isinstance(transition, dict):
                    transition_ref = sha(json.dumps(transition, ensure_ascii=False, sort_keys=True))
                    evidence["tool_protocol_transitions"][transition_ref] = transition
                    row["tool_protocol_transition_ref"] = transition_ref
        images = list(evidence["image_paths"])
        initial = self.root / "initial_observation/public_feedback.json"
        if initial.exists():
            feedback = read_json(initial)
            if not evidence.get("evidence"):
                evidence["initial_public_observation"] = feedback
            images.extend(public_images(feedback, initial.parent))
        budget = evidence.setdefault("budget", {})
        budget["max_chars"] = max_chars
        budget["serialized_chars"] = 0
        # The annotation and initial-observation fields are part of the actual
        # planner pack. Include the size field itself in this fixed-point count.
        for _ in range(8):
            size = len(json.dumps(evidence, ensure_ascii=False, sort_keys=True, default=str))
            if size == budget["serialized_chars"]:
                break
            budget["serialized_chars"] = size
        if budget["serialized_chars"] > max_chars:
            raise ValueError("annotated public evidence exceeds feedback.max_chars; no silent truncation")
        return evidence, images

    def _generation_evidence(self):
        access = campaign_information_access(self.config)
        if not access["world_fact_read"]:
            return []
        paths = [self.root / "initial_observation/generation_feedback.json",
            *sorted(self.root.glob("revisions/*/train/seed_*/generation_feedback.json"))[-4:]]
        records = []
        for path in paths:
            if not path.is_file():
                continue
            if not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError("generation fact evidence resolves outside the current campaign")
            digest = sha(path.read_bytes())
            records.append({"evidence_id": "generation_world:" + digest[7:],
                "path": str(path), "sha256": digest, "feedback": read_json(path)})
        return records

    def _generation_api(self):
        from tools.fede.aspire_native_worker import public_api_documentation

        access = campaign_information_access(self.config)
        return public_api_documentation(agent_profile=access["agent_profile"])

    def _call(self, messages, directory, *, role, generation_overrides=None):
        directory.mkdir(parents=True, exist_ok=True)
        if any((directory / name).exists() for name in
               ("request.json", "response.json", "provider_error.json")):
            raise ValueError("provider call artifacts are immutable")
        generation = {**self.config["generation"], **(generation_overrides or {})}
        maximum_output = generation["max_output_tokens"]
        token_bound = input_token_bound(messages)
        if self.session.remaining_budget("provider_calls") < 1:
            raise ValueError("provider call budget exhausted")
        if self.session.remaining_budget("output_tokens") < maximum_output:
            raise ValueError("insufficient output token budget for a provider request")
        if self.session.remaining_budget("input_tokens") < token_bound:
            raise ValueError("insufficient input token budget for a provider request")
        if self.session.remaining_budget("wall_seconds") < generation["provider_timeout_s"] + 10:
            raise ValueError("insufficient wall-time budget for a provider request")
        ensure_key()
        os.environ["FEDE_OPENAI_THINKING_TYPE"] = generation["thinking_type"]
        if self.provider is None:
            self.provider = provider_from_config(self.config, output=self.root)
        request = GenerationRequest(messages=tuple(messages), model=generation["model"],
                                    temperature=generation["temperature"],
                                    max_output_tokens=generation["max_output_tokens"],
                                    metadata={"role": role, "task": self.protocol.task,
                                              "information_access": campaign_information_access(self.config),
                                              "accounting": "request-receipt-v2",
                                              **{key: generation[key] for key in
                                                 ("thinking_type", "reasoning_effort", "response_format")
                                                 if key in generation}})
        write_json(directory / "request.json", request.as_dict())
        self.session.settle_costs("provider_call:" + str((directory / "request.json").relative_to(self.root)),
                                  {"provider_calls": 1})
        started = time.monotonic()
        try:
            response = self.provider.generate(request)
        except Exception as exc:
            error = {"type": type(exc).__name__, "error": str(exc),
                     "token_usage": "unknown: no provider receipt",
                     "conservative_budget_charge": {"input_tokens": token_bound,
                                                    "output_tokens": maximum_output,
                                                    "wall_seconds": time.monotonic() - started}}
            write_json(directory / "provider_error.json", error)
            self.session.settle_costs("provider_error:" + str(
                (directory / "provider_error.json").relative_to(self.root)), error["conservative_budget_charge"])
            event(self.root, "provider_failure", role=role, error_type=type(exc).__name__)
            raise
        write_json(directory / "response.json", {**response.as_dict(), "raw": response.raw})
        settlement = self._settle_response(directory / "response.json")
        event(self.root, "provider_response", role=role, model=response.model_id,
              usage=dict(response.usage), latency_s=response.latency_s)
        if settlement["over_budget"]:
            raise ValueError("actual provider usage exceeded task budget; response retained and charged")
        return response.text

    def generate(self):
        from tools.fede.aspire_debug_evidence import compact_history
        from tools.fede.aspire_native_worker import check_source

        self._runtime_integrity()
        method = self._method_requirements()
        if (self.root / "sealed_test.json").exists():
            raise ValueError("test has been sealed; learning is closed for this campaign")
        if self.session.remaining_budget("revisions") < 1:
            raise ValueError("program revision budget exhausted")
        api_path = Path(self.config["backend"]["public_api_document"])
        if not api_path.is_file():
            raise FileNotFoundError(f"worker public API document is missing: {api_path}")
        self._service_preflight()
        if not (self.root / "initial_observation/result.json").exists():
            self.probe()
        initial = read_json(self.root / "initial_observation/result.json")
        if initial.get("infrastructure_failure") or not initial.get("execution_complete", True):
            raise RuntimeError("native initial observation failed; resolve infrastructure before generation")
        context = compact_history(self.session.feedback_context())
        context["tool_protocol"] = tool_protocol(self.config)
        context["current_protocol_evidence"] = True
        if getattr(self, "previous_context", None):
            context["previous_development"] = compact_history(self.previous_context)
            previous = context["previous_development"]
            previous["tool_protocols"] = [tool_protocol(self._config_for_root(root))
                                          for root in getattr(self, "previous_roots", [])]
            previous["current_protocol_evidence"] = all(
                same_tool_protocol(self.config, self._config_for_root(root))
                for root in getattr(self, "previous_roots", []))
        # Keep task-local hypotheses usable, but never call them shared verified knowledge.
        context["skills"] = [skill for skill in context.get("skills", [])
                             if skill["scope"]["task"] == self.protocol.task][-6:]
        for skill in context["skills"]:
            if isinstance(skill["procedure"], str):
                skill["procedure"] = skill["procedure"][:3000]
        evidence, image_paths = self._public_evidence()
        images, image_receipts = image_content(image_paths)
        repair_targets = []
        if self.config.get("feedback", {}).get("repair_source"):
            from tools.fede.aspire_repair_context import build_repair_targets

            repair_options = {}
            if "max_repair_targets" in self.config.get("feedback", {}):
                repair_options["max_targets"] = self.config["feedback"]["max_repair_targets"]
            if "max_source_chars" in self.config.get("feedback", {}):
                source_limit = self.config["feedback"]["max_source_chars"]
                if type(source_limit) is not int or source_limit < 1:
                    raise ValueError("feedback.max_source_chars must be a positive integer")
                repair_options["max_source_chars"] = source_limit
            allow_static = self.config.get("feedback", {}).get("allow_static_failure_repair", False)
            if type(allow_static) is not bool:
                raise ValueError("feedback.allow_static_failure_repair must be boolean")
            static_target = (self._static_failure_repair_target(
                repair_options.get("max_source_chars", 30_000)) if allow_static else None)
            if static_target is not None:
                repair_targets = [static_target]
            else:
                repair_targets = build_repair_targets(
                    self._repair_compatible_roots(), evidence,
                    self.config.get("perception"), **repair_options)
            for target in repair_targets:
                source_config = self._config_for_root(Path(target.get("campaign", self.root)))
                target["source_tool_protocol"] = tool_protocol(source_config)
                target["current_tool_protocol"] = tool_protocol(self.config)
                transition = repair_protocol_transition(self.config, source_config)
                if isinstance(transition, dict):
                    target["tool_protocol_transition"] = transition
            if self.config.get("planning", {}).get("current_revision_only"):
                repair_targets = [target for target in repair_targets if any(
                    reason in {"latest_revision_first_seed", "latest_revision_last_seed"}
                    for reason in target.get("selection_reasons", []))][:1]
        sources = []
        successful_sources = []
        perception_history = []
        generation_diagnostics = []
        source_directories = []
        for root in [*getattr(self, "previous_roots", []), self.root]:
            directories = sorted((root / "revisions").glob("*"))
            root_config = (self.config if root == self.root else
                           tomllib.loads((root / "config.toml").read_text()))
            repair_transition = repair_protocol_transition(self.config, root_config)
            if repair_transition is not False:
                source_directories.extend((directory, root_config) for directory in directories)
            root_perception = root_config.get("perception")
            perception_history.append({"campaign": str(root), "perception": root_perception,
                                       "pointing": root_config.get("pointing", {"enabled": False}),
                                       "grasping": optional_tool(root_config, "grasping")})
            for revision_directory in directories:
                source_path = revision_directory / "program.py"
                receipts = [read_json(path) for path in revision_directory.glob("train/seed_*/result.json")]
                complete = [receipt for receipt in receipts if receipt.get("execution_complete")]
                successes = sum(bool(receipt.get("native_success")) for receipt in complete)
                if successes and source_path.exists() and same_tool_protocol(self.config, root_config):
                    successful_sources.append({"revision_id": revision_directory.name,
                        "program": source_path.read_text(), "source_path": str(source_path),
                        "completed_train_successes": successes,
                        "completed_train_attempts": len(complete), "perception": root_perception,
                        "pointing": root_config.get("pointing", {"enabled": False}),
                        "grasping": optional_tool(root_config, "grasping")})
            for path in sorted((root / "generation").glob("call_*/generation_error.json")):
                generation_diagnostics.append({"evidence_path": str(path), **read_json(path)})
        for directory, source_config in source_directories[-2:]:
            if (directory / "program.py").exists():
                sources.append({"revision_id": directory.name,
                                "source_tool_protocol": tool_protocol(source_config),
                                "tool_protocol_transition": repair_protocol_transition(self.config, source_config),
                                "program": (directory / "program.py").read_text()})
        prompt = {
            "task": self._task_prompt(),
            "information_access": campaign_information_access(self.config),
            "generation_evidence": self._generation_evidence(),
            "tool_availability": self._service_capabilities(),
            "protocol": "One program for randomized initial states; no seed-specific policy. "
                        "Only public API/robot state/RGB-D are allowed. Every evaluation resets. "
                        "Do not access env/APIS/native simulator, hidden object poses, scoring or files.",
            "budget": self.config["execution"], "history": context,
            "recent_programs": sources, "debug_evidence": evidence,
            "repair_targets": repair_targets,
            "experiment_iteration_rules": list(EXPERIMENT_ITERATION_RULES),
            "successful_programs": successful_sources[-2:], "perception_history": (
                compact_perception_history(perception_history)
                if self.config.get("feedback", {}).get("compact_perception_history") else perception_history),
            "attached_camera_frames": image_receipts,
            "recent_generation_errors": generation_diagnostics[-3:],
            "required_output": {
                "observed_facts": [{"claim": "one checkable observation", "evidence_id": "exact evidence path/id",
                                    "field_path_or_frame": "numeric field or actual camera frame",
                                    "kind": "direct_numeric | visual_observation | inference"}],
                "hypotheses": ["up to three falsifiable causes"],
                "hypothesis": "one selected repair hypothesis or an initial strategy",
                "expected_change": "the public observation that should improve",
                "falsification": "the observation that would disprove the hypothesis",
                "program": "complete Python source using the documented API",
                "skill_candidates": [],
                "skill_usage": [{"skill_id": "only if actually used", "code_span": "corresponding code"}],
            },
            "instructions": "Return one JSON object. Use cumulative failures and preserve known "
                            "successes. Check native API result semantics. Never assume an executed "
                            "call achieved a grasp. When the same strategy fails, change the "
                            "physical strategy, not just constants. Do not claim a proposed repair "
                            "is validated. Any candidate skill remains under_test. "
                            "Prior model claims are unverified hypotheses, never trusted measurements. "
                            "A negative z does not establish a frame error or table height; use the "
                            "documented calibrated RGB-D transforms without invented offsets or clamps. "
                            "Check a principal-axis claim against the numeric matrix columns. "
                            "Separate API compatibility failures from physical failures. After the same "
                            "physical strategy fails twice, retract unsupported assumptions and test a "
                            "different causal hypothesis with a measured intermediate observation. "
                            "Refresh public get_observation at important manipulation stages, print "
                            "target/actual robot poses, segmentation score/extent and gripper states; "
                            "cached recorder snapshots can be stale as indicated by their step labels. "
                            "Verify a grasp before continuing a transfer; command completion is not "
                            "evidence of contact or successful object transport.",
        }
        if campaign_information_access(self.config)["world_fact_read"]:
            prompt["protocol"] = OFFLINE_CONTRACT
        if self.config.get("planning", {}).get("current_revision_only") and repair_targets:
            current = repair_targets[0]
            prompt["repair_targets"] = [current]
            prompt["current_repair_target"] = {
                key: current[key] for key in ("campaign", "revision_id", "source_sha256", "evidence_ids")}
        if method is not None:
            prompt["method_requirements"] = method
        review_receipt = None
        review = self.config.get("feedback", {})
        call_id = f"call_{len(list((self.root / 'generation').glob('call_*'))):03d}"
        directory = self.root / "generation" / call_id
        if review.get("public_review_path"):
            from tools.fede.aspire_public_review import load_public_review

            review_body, review_receipt = load_public_review(
                review["public_review_path"], review["public_review_sha256"], project_root=ROOT,
                campaign_roots=[*getattr(self, "previous_roots", []), self.root],
                repair_targets=prompt["repair_targets"], policy=review.get("public_review_policy", "required"))
            if review_body is not None:
                prompt["external_public_review"] = review_body
        memory_receipt = None
        if review.get("experiment_memory_path"):
            prompt["experiment_memory"], memory_receipt = self._experiment_memory(directory)
            for attempt in prompt["experiment_memory"]["attempts"]:
                attempt["source_tool_protocol"] = tool_protocol(self._config_for_root(Path(attempt["campaign"])))
                attempt["same_tool_protocol_as_current"] = same_tool_protocol(
                    self.config, self._config_for_root(Path(attempt["campaign"])))
        configure_verified_edits(prompt, self.config.get("repair_edits", {}),
                                 max_source_chars=self.config.get("feedback", {}).get("max_source_chars", 30_000))
        messages = [{"role": "system", "content": "You are FEDE's offline CaP program generator "
                     "and debugger. Native physical execution, not self-assessment, validates changes.\n"
                     + self._generation_api()},
                    {"role": "user", "content": [{"type": "text", "text": json.dumps(prompt,
                                                          ensure_ascii=False, default=str)}, *images]}]
        write_json(directory / "evidence_receipt.json", {
            "image_content_included": bool(images), "images": image_receipts,
            "image_unavailable": not bool(images), "api_sha256": sha(api_path.read_bytes()),
            "effective_api_sha256": sha(self._generation_api()),
            "information_access": campaign_information_access(self.config),
            "task_prompt_sha256": sha(self._task_prompt()),
            "tool_availability": self._service_capabilities(),
            "feedback_partitions": ["train"], "selection_or_test_feedback": False})
        if review_receipt is not None:
            write_json(directory / "public_review_receipt.json", review_receipt)
        if memory_receipt is not None:
            write_json(directory / "experiment_memory_receipt.json", memory_receipt)
        if self.config.get("feedback", {}).get("repair_source"):
            write_json(directory / "repair_source_receipt.json", {
                "scope": "implementation-only failed training programs, not certified skills",
                "targets": [{key: value for key, value in target.items() if key != "program"}
                            for target in repair_targets],
                "planner_receives_failed_source": bool(
                    self.config.get("planning", {}).get("include_repair_source")),
                "native_scoring_or_policy_success_claim_changed": False})
        if self.config.get("planning", {}).get("enabled"):
            messages = self._staged_messages(prompt, images, self._generation_api(), directory)
        response = self._call(messages, directory, role="actor")
        try:
            proposal = parse_proposal(response, verified_edits="verified_edit_contract" in prompt)
            write_json(directory / "model_proposal.json", proposal)
            if "verified_edit_contract" in prompt and proposal.get("implementation_status") != "needs_new_plan":
                proposal, application = apply_verified_edit_proposal(proposal, prompt)
                write_json(directory / "edit_application.json", application)
        except ValueError as exc:
            stored = read_json(directory / "response.json")
            choices = stored.get("raw", {}).get("choices", [])
            write_json(directory / "generation_error.json", {
                "type": "IncompleteOrMalformedGeneration", "error": str(exc),
                "returned_content_characters": len(response),
                "finish_reason": choices[0].get("finish_reason") if choices else None,
                "response_sha256": sha((directory / "response.json").read_bytes()),
                "all_usage_charged": True, "robot_policy_execution_started": False})
            raise
        write_json(directory / "proposal.json", proposal)
        if proposal.get("implementation_status") == "needs_new_plan":
            write_json(directory / "generation_error.json", {
                "type": "ImplementationRequestsNewPlan", "reason": proposal.get("hypothesis"),
                "all_usage_charged": True, "robot_policy_execution_started": False})
            raise ValueError("implementation declined the public plan; no policy executed")
        # Static failures remain revisions so their feedback can drive the next repair.
        static_error = None
        try:
            check_source(proposal["program"])
            check_unavailable_tool_references(
                proposal["program"], self._service_capabilities()["unavailable_functions"])
            if method is not None:
                check_required_public_tools(proposal["program"], method["required_public_tools"])
        except (SyntaxError, ValueError, AttributeError) as exc:
            static_error = {"type": type(exc).__name__, "error": str(exc),
                            "physical_execution_started": False}
            write_json(directory / "static_error.json", static_error)
        contract_receipt = None
        if method is not None and "retention_contract" in method:
            from tools.fede.aspire_retention_contract import (
                canonical,
                validate_retention_contract,
            )

            # Run only the extracted pure function; never execute the controller here.
            # Infrastructure/protocol errors propagate rather than becoming policy evidence.
            contract_receipt = validate_retention_contract(proposal["program"])
            if contract_receipt["spec_sha256"] != sha(canonical(method["retention_contract"])):
                raise RuntimeError("retention contract changed after prompt construction")
            write_json(directory / "retention_contract_receipt.json", contract_receipt)
            proposal["retention_contract_validation"] = {
                "passed": contract_receipt["passed"],
                "receipt_sha256": sha((directory / "retention_contract_receipt.json").read_bytes()),
                "spec_sha256": contract_receipt["spec_sha256"],
                "suite_sha256": contract_receipt["suite_sha256"],
            }
            if not contract_receipt["passed"]:
                contract_error = {"type": "RetentionContractRejected",
                    "error": contract_receipt.get("error") or "synthetic retention cases failed",
                    "failed_cases": [row["id"] for row in contract_receipt["cases"] if not row["passed"]],
                    "case_results": [{"id": row["id"], "allowed_results": row["allowed_results"],
                        "returned": row["result"].get("returned"),
                        "execution_error": row["result"].get("error") or row["result"].get("failure_kind")}
                        for row in contract_receipt["cases"] if not row["passed"]],
                    "receipt_sha256": sha((directory / "retention_contract_receipt.json").read_bytes()),
                    "physical_execution_started": False}
                if static_error is None:
                    static_error = contract_error
                else:
                    static_error["retention_contract_error"] = contract_error
                write_json(directory / "static_error.json", static_error)
        if static_error is None:
            # Evidence corruption is a campaign error, not a generated-policy failure.
            static_error = self._duplicate_policy(proposal["program"])
            if static_error:
                write_json(directory / "static_error.json", static_error)
        proposal["static_validation"] = {"passed": static_error is None, "error": static_error}
        revision = self.session.add_revision(proposal["program"], hypothesis=proposal)
        revision_id = revision.revision_id
        revision_dir = self.root / "revisions" / revision_id
        revision_dir.mkdir(parents=True, exist_ok=True)
        (revision_dir / "program.py").write_text(proposal["program"] + "\n")
        write_json(revision_dir / "proposal.json", proposal)
        if contract_receipt is not None:
            write_json(revision_dir / "retention_contract_receipt.json", contract_receipt)
        if static_error:
            write_json(revision_dir / "static_error.json", static_error)
        write_json(revision_dir / "provenance.json", {"generation": str(directory),
                   "source_sha256": sha((revision_dir / "program.py").read_bytes())})
        shown = {skill["skill_id"] for skill in context["skills"]}
        write_json(revision_dir / "skill_usage.json", {
            "retrieved": sorted(shown), "shown_to_model": sorted(shown),
            "model_claimed_uses": [item for item in proposal.get("skill_usage", [])
                                   if isinstance(item, dict) and item.get("skill_id") in shown],
            "execution_of_claimed_span_verified": False,
            "causal_benefit_established": False,
        })
        for index, skill in enumerate(proposal.get("skill_candidates", [])[:3]):
            if not isinstance(skill, dict) or not skill.get("procedure"):
                continue
            kind = skill.get("kind", "debug")
            if kind not in {"generation", "debug", "executable"}:
                continue
            self.session.register_skill(
                f"{revision_id}_skill{index}", kind=kind, procedure=str(skill["procedure"]),
                source_revision_id=revision_id, triggers=tuple(skill.get("triggers", [])),
                counterexamples=tuple(skill.get("counterexamples", [])),
            )
        event(self.root, "revision_created", revision_id=revision_id)
        return revision_id

    def _staged_messages(self, prompt, images, api_text, directory):
        """A fresh public-evidence diagnosis precedes a separate code generation call."""
        from tools.fede.aspire_staged_generation import (
            build_implementation_prompt,
            build_planner_prompt,
        )

        planning_directory = directory / "planning"
        planner_prompt = build_planner_prompt(prompt, include_repair_source=bool(
            self.config.get("planning", {}).get("include_repair_source")))
        write_json(planning_directory / "public_prompt.json", planner_prompt)
        messages = [{"role": "system", "content":
            "Diagnose the robot task from its public tool contract and measured training feedback. "
            "Return a short final engineering plan and its tests, not code or extended reasoning. "
            "Past failures do not establish the correctness of prior computed targets.\n" + api_text},
            {"role": "user", "content": [{"type": "text", "text": json.dumps(planner_prompt,
                ensure_ascii=False, default=str)}, *images]}]
        overrides = {key: self.config["planning"][key] for key in
                     ("max_output_tokens", "thinking_type", "reasoning_effort", "response_format")
                     if key in self.config["planning"]}
        public_plan = self._call(messages, planning_directory, role="public_evidence_planner",
                                 generation_overrides=overrides)
        response_path = planning_directory / "response.json"
        stored = read_json(response_path)
        choices = stored.get("raw", {}).get("choices", [])
        finish = choices[0].get("finish_reason") if choices else None
        try:
            implementation = build_implementation_prompt(
                prompt, public_plan, plan_id=str(planning_directory), finish_reason=finish,
                plan_source_sha256=sha(response_path.read_bytes()))
            if implementation["plan_preconditions"]["requires_new_plan"]:
                raise ValueError("planner public preconditions failed; no code generation dispatched: "
                                 + json.dumps(implementation["plan_preconditions"], ensure_ascii=False))
        except ValueError as exc:
            write_json(directory / "generation_error.json", {
                "type": "UnusablePublicPlan", "error": str(exc),
                "returned_content_characters": len(public_plan), "finish_reason": finish,
                "response_sha256": sha(response_path.read_bytes()),
                "all_usage_charged": True, "robot_policy_execution_started": False})
            raise
        write_json(directory / "implementation_prompt.json", implementation)
        output_contract = ("Return one JSON object with base_source_sha256, localized edits and hypothesis; "
                           "do not return a full program. " if "verified_edit_contract" in prompt else
                           "Return one JSON object with program and hypothesis. ")
        return [{"role": "system", "content":
            "Implement the supplied final engineering plan using only this public API. " + output_contract +
            "The plan is a proposal; only native physical trials can validate it.\n" + api_text},
            {"role": "user", "content": [{"type": "text", "text": json.dumps(implementation,
                ensure_ascii=False, default=str)}, *images]}]

    def _revision_source(self, revision_id):
        revision = self.session.get_revision(revision_id)
        path = self.root / "revisions" / revision_id / "program.py"
        expected = revision.source + "\n"
        if path.read_text() != expected:
            raise ValueError("revision program changed after registration")
        from tools.fede.aspire_retention_contract import canonical, contract_spec, enabled

        if enabled(self.config.get("method")):
            validation = revision.hypothesis.get("retention_contract_validation", {})
            if (validation.get("passed") is not True
                    or revision.hypothesis.get("static_validation", {}).get("passed") is not True):
                raise ValueError("retention contract has not passed for this registered source")
            # The registered campaign root may use the workspace's existing runs
            # storage alias. Reject redirects below that root, not the root alias.
            receipt_path = self.root.resolve() / "revisions" / revision_id / "retention_contract_receipt.json"
            if receipt_path.resolve() != receipt_path or not receipt_path.is_file():
                raise ValueError("retention receipt is missing or redirected")
            raw = receipt_path.read_bytes()
            receipt = json.loads(raw)
            if (sha(raw) != validation.get("receipt_sha256")
                    or receipt.get("passed") is not True
                    or receipt.get("source_sha256") != revision.source_hash
                    or receipt.get("source_artifact_sha256") != sha(expected)
                    or receipt.get("spec_sha256") != validation.get("spec_sha256")
                    or receipt.get("spec_sha256") != sha(canonical(contract_spec()))
                    or receipt.get("suite_sha256") != validation.get("suite_sha256")):
                raise ValueError("retention receipt differs from the registered source or contract")
        return expected

    def _duplicate_policy(self, source):
        """Avoid paying for a physical rerun of an identical measured policy.

        Only compare matching segmentation, pointing and grasping protocols. A new backend can
        change the behavior of identical source, so its old scores cannot reject it.
        Comments and formatting do not make a new physical hypothesis.
        """
        use_normalization = self.config.get("feedback", {}).get("conservative_fingerprint")
        if use_normalization:
            from tools.fede.aspire_policy_fingerprint import normalize_policy

            normalized = normalize_policy(source)
            fingerprint = normalized["fingerprint"]
        else:
            fingerprint = ast.dump(ast.parse(source), include_attributes=False)
        for root in [*getattr(self, "previous_roots", []), self.root]:
            config_path = root / "config.toml"
            session = self.session
            if root != self.root:
                config = tomllib.loads(config_path.read_text())
                if not same_tool_protocol(config, self.config):
                    continue
                protocol = read_json(root / "learning/protocol.json")["protocol"]
                session = TaskDebugSession(root / "learning", TaskDebugProtocol(**protocol))
            measured = {}
            for row in session.episodes:
                if row["partition"] == "train" and row["execution_complete"]:
                    self._check_episode_evidence(row)
                    measured.setdefault(row["revision_id"], []).append(Path(row["evidence"]["path"]) / "result.json")
            for revision_id, complete in measured.items():
                path = root / "revisions" / revision_id / "program.py"
                registered = session.get_revision(revision_id).source + "\n"
                if not path.is_file() or path.read_text() != registered:
                    raise RuntimeError("measured program source no longer matches its training ledger")
                try:
                    if use_normalization:
                        previous_normalized = normalize_policy(registered)
                        previous = previous_normalized["fingerprint"]
                    else:
                        previous = ast.dump(ast.parse(registered), include_attributes=False)
                except SyntaxError:
                    continue
                if fingerprint == previous:
                    rejection = {"type": "DuplicateMeasuredPolicy",
                            "error": "This policy already has completed training evidence; change a causal action or observation.",
                            "previous_program": str(path),
                            "previous_program_sha256": sha(path.read_bytes()),
                            "training_evidence": [str(item) for item in complete],
                            "comparison": "exact_python_ast_without_comments_or_locations",
                            "physical_execution_started": False}
                    if use_normalization:
                        rejection.update(comparison="conservative_python_ast_normalization",
                            proposed_normalization=normalized["normalization"],
                            previous_normalization=previous_normalized["normalization"])
                    return rejection
        return None

    def _check_episode_evidence(self, row):
        evidence = row["evidence"]
        path = Path(evidence["path"]) / "result.json"
        if not path.is_file() or evidence.get("result_sha256") != sha(path.read_bytes()):
            raise ValueError("native result evidence changed after session recording")

    def _experiment_memory(self, directory):
        """Seeded history plus verified completed current train attempts, at most three."""
        config = self.config["feedback"]
        roots = [*getattr(self, "previous_roots", []), self.root]
        body, receipt = load_experiment_memory(
            config["experiment_memory_path"], config["experiment_memory_sha256"], project_root=ROOT,
            campaign_roots=roots, task=self.protocol.task)
        if not config.get("experiment_memory_include_current"):
            return body, receipt
        attempts = [{"campaign": row["campaign"], "revision_id": row["revision_id"], "seed": row["seed"],
                     **row["artifacts"]} for row in body["attempts"]]
        current_records = []
        root = self.root.resolve()
        for row in self.session.episodes:
            # Do not even open artifacts from other partitions or incomplete attempts.
            if (row.get("partition") != "train" or row.get("execution_complete") is not True
                    or row.get("purpose") != "evaluation"):
                continue
            identity, seed = row.get("revision_id"), row.get("seed")
            if (not isinstance(identity, str) or not re.fullmatch(r"r\d{3,}_[0-9a-f]{12}", identity)
                    or type(seed) is not int or seed not in range(101, 126) or row.get("task") != self.protocol.task):
                raise ValueError("current experiment memory requires registered train identity")
            revision = root / "revisions" / identity
            episode = revision / "train" / f"seed_{seed:03d}"
            evidence = row.get("evidence", {})
            if Path(evidence.get("path", "")).resolve() != episode:
                raise ValueError("current experiment memory evidence is not the allowed train path")
            paths = {"source": revision / "program.py", "result": episode / "result.json",
                     "public_feedback": episode / "public_feedback.json"}
            if any(path.resolve() != path for path in paths.values()):
                raise ValueError("current experiment memory public path must not escape through symlinks")
            self._check_episode_evidence(row)
            result = read_json(paths["result"])
            if result.get("infrastructure_failure") is True:
                continue
            source = paths["source"].read_bytes()
            registered = self.session.get_revision(identity)
            if (source != (registered.source + "\n").encode()
                    or row.get("revision_hash") != registered.revision_hash):
                raise ValueError("current experiment memory source differs from registered revision")
            if (result.get("schema") != "fede.aspire.paper-attempt.v1" or result.get("task") != self.protocol.task
                    or type(result.get("seed")) is not int or result["seed"] != seed
                    or result.get("probe") is not False or result.get("execution_complete") is not True
                    or result.get("infrastructure_failure") is not False or type(result.get("native_success")) is not bool
                    or result["native_success"] != row.get("success") or result.get("program_hash") != sha(source)):
                raise ValueError("current experiment memory result identity differs from registered attempt")
            feedback_hash = evidence.get("public_feedback_sha256")
            if not isinstance(feedback_hash, str) or feedback_hash != sha(paths["public_feedback"].read_bytes()):
                raise ValueError("current experiment memory public feedback hash missing or changed")
            attempt = {"campaign": str(root), "revision_id": identity, "seed": seed,
                       "source": {"path": str(paths["source"]), "sha256": sha(source)},
                       "result": {"path": str(paths["result"]), "sha256": evidence["result_sha256"]},
                       "public_feedback": {"path": str(paths["public_feedback"]), "sha256": feedback_hash}}
            key = (str(root), identity, seed)
            previous = next((item for item in attempts if (item["campaign"], item["revision_id"], item["seed"]) == key), None)
            if previous is not None:
                if previous != attempt:
                    raise ValueError("current experiment memory conflicts with bootstrap attempt")
                attempts.remove(previous)
            attempts.append(attempt)
            current_records.append({"episode_id": row["episode_id"], "revision_id": identity, "seed": seed,
                                    "result_sha256": evidence["result_sha256"], "public_feedback_sha256": feedback_hash})
        selected = attempts[-3:]
        manifest = {"schema": "fede.aspire.experiment_memory_manifest.v1", "attempts": selected}
        path = Path(directory) / "experiment_memory_manifest.json"
        write_json(path, manifest)
        derived, derived_receipt = load_experiment_memory(
            path, sha(path.read_bytes()), project_root=ROOT, campaign_roots=roots, task=self.protocol.task)
        derived["scope"] = ("Historical public training attempts: validated bootstrap order followed by completed current train ledger order, "
                            "deduplicated and limited to the latest three; not current-source facts or editable repair targets.")
        derived["limitations"][0] = ("Bootstrap artifact hashes are explicitly pinned; its campaign ledgers are not reread. "
                                    "Current attempts additionally match registered source, result hash, public-feedback hash and train ledger identity.")
        derived_receipt.update(bootstrap_manifest_path=receipt["manifest_path"],
            bootstrap_manifest_sha256=receipt["manifest_sha256"], include_current=True,
            current_completed_attempts_seen=len(current_records),
            current_attempt_count=sum(any(item["revision_id"] == row["revision_id"] and item["seed"] == row["seed"]
                and item["campaign"] == str(root) for item in selected) for row in current_records),
            current_episode_records=[row for row in current_records if any(
                item["revision_id"] == row["revision_id"] and item["seed"] == row["seed"]
                and item["campaign"] == str(root) for item in selected)],
            selection_order="validated bootstrap order then current completed train ledger order; deduplicate and retain last three")
        return derived, derived_receipt

    def evaluate(self, revision_id, partition, seeds=None):
        self._runtime_integrity()
        if partition not in {"train", "selection"}:
            raise ValueError("use the sealed test command for holdout evaluation")
        if (self.root / "sealed_test.json").exists():
            raise ValueError("test has been sealed; development is closed")
        allowed = list(range(101, 126)) if partition == "train" else list(range(126, 151))
        seeds = allowed if seeds is None else list(seeds)
        if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(allowed):
            raise ValueError("invalid or overlapping seed partition")
        source = self._revision_source(revision_id)
        rows = []
        for seed in seeds:
            directory = self.root / "revisions" / revision_id / partition / f"seed_{seed:03d}"
            marker = directory / "session_record.json"
            request = {"task": self.protocol.task, "seed": seed, "source": source,
                       **self.config["execution"]}
            if marker.exists():
                row = read_json(marker)
                if row not in self.session.episodes:
                    raise ValueError("attempt marker does not match immutable session evidence")
                self._check_episode_evidence(row)
                rows.append(self._worker(request, directory))
                continue
            # The session consumes the episode on recording, including failed launches.
            if self.session.remaining_budget("episodes") < 1:
                raise ValueError("physical episode budget exhausted")
            if self.session.remaining_budget("sim_steps") < self.config["execution"]["max_steps"]:
                raise ValueError("insufficient remaining simulation budget for an episode")
            if self.session.remaining_budget("wall_seconds") < self.config["backend"]["timeout_s"] + 10:
                raise ValueError("insufficient wall-time budget for an episode")
            result = self._worker(request, directory)
            evidence = {"path": str(directory), "result_sha256": sha((directory / "result.json").read_bytes())}
            public_feedback = directory / "public_feedback.json"
            if public_feedback.is_file():
                evidence["public_feedback_sha256"] = sha(public_feedback.read_bytes())
            record = self.session.record_episode(
                revision_id, seed, partition, success=bool(result.get("native_success")),
                execution_complete=bool(result.get("execution_complete", False)),
                error=result.get("error"), evidence=evidence,
                initial_state_hash=result.get("initial_state_hash"),
                physical_episode_id="native_" + sha(str(directory.resolve()))[7:31],
                costs={"sim_steps": int(result.get("steps_executed", 0)),
                       "wall_seconds": float(result.get("wall_duration_s", 0))},
            )
            write_json(marker, record.as_dict() if hasattr(record, "as_dict") else record)
            rows.append(result)
            event(self.root, "episode", revision_id=revision_id, partition=partition, seed=seed,
                  native_success=bool(result.get("native_success")),
                  execution_complete=bool(result.get("execution_complete", False)))
            print(json.dumps({"revision": revision_id, "partition": partition, "seed": seed,
                              "success": bool(result.get("native_success"))}), flush=True)
            if result.get("infrastructure_failure"):
                raise RuntimeError("native infrastructure failed; see retained episode artifacts")
        summary = {"revision_id": revision_id, "partition": partition, "seeds": seeds,
                   "successes": sum(bool(x.get("native_success")) for x in rows), "total": len(rows),
                   "execution_complete": sum(bool(x.get("execution_complete")) for x in rows)}
        summary["success_rate"] = summary["successes"] / summary["total"]
        write_json(self.root / "revisions" / revision_id / f"{partition}_summary.json", summary)
        return summary

    def verify_skill(self, skill_id):
        """Fresh provider context: public API + one skill, without the author's program."""
        self._runtime_integrity()
        skills = self.session.feedback_context()["skills"]
        skill = next((row for row in skills if row["skill_id"] == skill_id), None)
        if skill is None:
            raise ValueError("unknown task-local skill candidate")
        self._service_preflight()
        session_id = "verifier_" + uuid.uuid4().hex[:16]
        directory = self.root / "skill_verification" / session_id
        public_skill = {key: skill[key] for key in
                        ("skill_id", "kind", "procedure", "scope", "triggers", "counterexamples")}
        messages = [
            {"role": "system", "content": "Independently write a complete Python program using only "
             "this public API. You do not receive the author's source, chat, or failures. Return a JSON "
             "object with program and hypothesis. Keep native execution and grader immutable.\n"
             + self._generation_api()},
            {"role": "user", "content": json.dumps({"task": self.protocol.task,
             "goal": self._task_prompt(), "tool_availability": self._service_capabilities(),
             "skill_under_test": public_skill, "execution_budget": self.config["execution"]})},
        ]
        reply = self._call(messages, directory / "generation", role="independent_skill_verifier")
        proposal = parse_proposal(reply)
        write_json(directory / "context_receipt.json", {"independent_session_id": session_id,
                   "skill_id": skill_id, "source_history_visible": False,
                   "source_program_visible": False, "input_skill": public_skill})
        revision = self.session.add_revision(proposal["program"], {
            "kind": "independent_skill_verification", "hypothesis": proposal.get("hypothesis"),
            "independent_session_id": session_id, "skill_id": skill_id})
        episode_ids = []
        for seed in range(126, 131):
            if self.session.remaining_budget("episodes") < 1:
                raise ValueError("physical episode budget exhausted")
            if self.session.remaining_budget("sim_steps") < self.config["execution"]["max_steps"]:
                raise ValueError("insufficient simulation budget for skill verification")
            if self.session.remaining_budget("wall_seconds") < self.config["backend"]["timeout_s"] + 10:
                raise ValueError("insufficient wall-time budget for skill verification")
            attempt = directory / f"seed_{seed:03d}"
            result = self._worker({"task": self.protocol.task, "seed": seed,
                                   "source": proposal["program"], **self.config["execution"]}, attempt)
            row = self.session.record_episode(revision.revision_id, seed, "selection",
                success=bool(result.get("native_success")),
                execution_complete=bool(result.get("execution_complete")),
                error=result.get("error"), purpose="skill_verification",
                initial_state_hash=result.get("initial_state_hash"),
                evidence={"path": str(attempt), "independent_session_id": session_id, "skill_id": skill_id,
                          "result_sha256": sha((attempt / "result.json").read_bytes())},
                physical_episode_id="native_" + sha(str(attempt.resolve()))[7:31],
                costs={"sim_steps": int(result.get("steps_executed", 0)),
                       "wall_seconds": float(result.get("wall_duration_s", 0))})
            episode_ids.append(row["episode_id"])
            if result.get("infrastructure_failure"):
                break
        receipt = self.session.record_skill_verification(skill_id, independent_session_id=session_id,
                                                        episode_ids=episode_ids, source_history_visible=False)
        write_json(directory / "verification.json", receipt)
        return receipt

    def learn_train_screen(self, max_rounds, seeds):
        """Run a bounded one-seed development screen without promotion or selection.

        Generation/validation exceptions propagate. A complete failed native
        trial may inform the next round; infrastructure failure stops the run.
        """
        if type(max_rounds) is not int or not 1 <= max_rounds <= 3:
            raise ValueError("learn-screen requires between 1 and 3 rounds")
        if (not isinstance(seeds, (list, tuple)) or len(seeds) != 1
                or type(seeds[0]) is not int or seeds[0] not in self.protocol.train_seeds):
            raise ValueError("learn-screen requires one explicit training seed")
        rounds = []
        for _ in range(max_rounds):
            revision = self.generate()
            if (self.root / "revisions" / revision / "static_error.json").exists():
                event(self.root, "static_screen_failed", revision_id=revision,
                      physical_execution_started=False, mode="train_screen_only")
                rounds.append({"revision_id": revision, "status": "static_screen_failed"})
                continue
            summary = self.evaluate(revision, "train", list(seeds))
            result = read_json(self.root / "revisions" / revision / "train" / f"seed_{seeds[0]:03d}/result.json")
            if result.get("infrastructure_failure") or result.get("execution_complete") is not True:
                raise RuntimeError("train screen infrastructure or incomplete execution; automatic iteration stopped")
            rounds.append({"revision_id": revision, "status": "complete", "summary": summary})
            event(self.root, "train_screen_complete", revision_id=revision, seeds=list(seeds),
                  native_success=result.get("native_success") is True,
                  selection_or_test_started=False)
            if result.get("native_success") is True:
                return {"status": "train_screen_success", "revision_id": revision, "rounds": rounds,
                        "seeds": list(seeds), "selection_or_test_started": False}
        return {"status": "train_screen_round_budget_reached", "rounds": rounds,
                "seeds": list(seeds), "selection_or_test_started": False}

    def learn(self, max_rounds):
        for _ in range(max_rounds):
            revision = self.generate()
            if (self.root / "revisions" / revision / "static_error.json").exists():
                event(self.root, "static_screen_failed", revision_id=revision,
                      physical_execution_started=False)
                continue
            # First screen three predefined training states before the 25-seed regression gate.
            self.evaluate(revision, "train", [101])
            first_result = read_json(self.root / "revisions" / revision / "train/seed_101/result.json")
            if first_result.get("error"):
                event(self.root, "execution_error_screen_stopped", revision_id=revision,
                      unexecuted_screen_seeds=[102, 103])
                continue
            screen = self.evaluate(revision, "train", [101, 102, 103])
            if screen["successes"] == 0:
                event(self.root, "screen_failed", revision_id=revision)
                continue
            result = self.evaluate(revision, "train")
            decision = self.session.consider_revision(revision)
            if not self._previous_regression_passed(revision):
                decision.update(eligible_for_selection=False, accepted=False,
                                reason="rejected: regression on validated prior development successes")
            write_json(self.root / "revisions" / revision / "retention_decision.json", decision)
            if decision.get("eligible_for_selection", decision.get("accepted")) and result["success_rate"] >= 0.96:
                selected = self.evaluate(revision, "selection")
                selection_decision = self.session.select_revision(revision)
                if (selection_decision["accepted"] and selected["success_rate"] >= 0.96
                        and selected["execution_complete"] == 25):
                    event(self.root, "ready_to_freeze", revision_id=revision)
                    return {"status": "ready_to_freeze", "revision_id": revision, "selection": selected}
        return {"status": "round_budget_reached", "learning": self.session.feedback_context()}

    def _previous_regression_passed(self, revision_id):
        previous = getattr(self, "previous_context", None) or {}
        baseline = previous.get("best_validated_revision_id")
        required = {row["seed"] for row in previous.get("episodes", [])
                    if row["revision_id"] == baseline and row.get("success")
                    and row["partition"] == "train" and row["purpose"] == "evaluation"}
        current = {row["seed"] for row in self.session.episodes
                   if row["revision_id"] == revision_id and row.get("success")
                   and row["partition"] == "train" and row["purpose"] == "evaluation"}
        return required <= current

    def freeze(self, revision_id):
        self._runtime_integrity()
        if (self.root / "sealed_test.json").exists():
            raise ValueError("holdout already sealed")
        source = self._revision_source(revision_id).encode()
        if not self._previous_regression_passed(revision_id):
            raise ValueError("prior validated training successes regressed")
        selection = self.session.selection_scores([revision_id])[0]
        if not selection["complete"] or selection["successes"] < 24:
            raise ValueError("pre-registered selection gate requires at least 24/25 and complete evidence")
        for row in self.session.episodes:
            if row["revision_id"] == revision_id and row["purpose"] == "evaluation":
                self._check_episode_evidence(row)
        learning_seal = self.session.seal_holdout(revision_id=revision_id)
        (self.root / "frozen_program.py").write_bytes(source)
        manifest = {"revision_id": revision_id, "program_sha256": sha(source),
                    "test_seeds": list(range(1, 101)), "sealed_unix_time": time.time(),
                    "learning_seal": learning_seal, "selection": selection,
                    "one_execution_per_seed": True, "test_retries_or_model_calls": False}
        write_json(self.root / "sealed_test.json", manifest)
        write_json(self.root / "sealed_test_integrity.json", {"manifest_sha256": sha(
            (self.root / "sealed_test.json").read_bytes())})
        return manifest

    def test(self):
        self._runtime_integrity()
        manifest = read_json(self.root / "sealed_test.json")
        integrity = read_json(self.root / "sealed_test_integrity.json")
        if integrity["manifest_sha256"] != sha((self.root / "sealed_test.json").read_bytes()):
            raise ValueError("sealed test manifest changed")
        if manifest["test_seeds"] != list(self.protocol.test_seeds):
            raise ValueError("sealed test seeds differ from the frozen protocol")
        if manifest["learning_seal"] != self.session.seal_holdout(manifest["revision_id"]):
            raise ValueError("test manifest does not match the learning seal")
        source = (self.root / "frozen_program.py").read_bytes()
        if sha(source) != manifest["program_sha256"]:
            raise ValueError("frozen policy modified after sealing")
        rows = []
        development_states = set(manifest["learning_seal"].get("development_initial_state_hashes", []))
        test_states = set()
        for seed in manifest["test_seeds"]:
            directory = self.root / "sealed_evaluation" / f"seed_{seed:03d}"
            request = {"task": self.protocol.task, "seed": seed,
                       "source": source.decode(), **self.config["execution"]}
            receipt_path, result_path = directory / "test_receipt.json", directory / "result.json"
            identity = {"seed": seed, "program_sha256": manifest["program_sha256"],
                        "request_sha256": sha(json.dumps(request, sort_keys=True))}
            previous = read_json(receipt_path) if receipt_path.exists() else None
            if previous:
                if (not result_path.exists() or previous != {
                        **identity, "result_sha256": sha(result_path.read_bytes())}):
                    raise ValueError("sealed test result or identity changed after recording")
            elif result_path.exists():
                # A crash after worker completion may precede the driver's receipt.
                artifacts = read_json(directory / "artifact_manifest.json") if (
                    directory / "artifact_manifest.json").exists() else {}
                expected = next((item.get("sha256") for item in artifacts.get("files", [])
                                 if item.get("path") == "result.json"), None)
                if not expected or "sha256:" + expected != sha(result_path.read_bytes()):
                    raise ValueError("unreceipted test result requires audit; automatic rerun forbidden")
            result = self._worker(request, directory)
            write_json(receipt_path, {**identity, "result_sha256": sha(result_path.read_bytes())})
            initial = result.get("initial_state_hash")
            rows.append({"seed": seed, **result, "initial_state_missing": not bool(initial),
                         "initial_state_overlaps_development": bool(initial and initial in development_states),
                         "initial_state_duplicate_within_test": bool(initial and initial in test_states)})
            if initial:
                test_states.add(initial)
            event(self.root, "sealed_test_episode", seed=seed,
                  native_success=bool(result.get("native_success")))
            print(json.dumps({"test_seed": seed, "success": bool(result.get("native_success"))}), flush=True)
            if result.get("infrastructure_failure"):
                break
        successes = sum(bool(row.get("native_success")) for row in rows)
        comparable = (len(rows) == 100 and all(row.get("execution_complete")
                      and not row["initial_state_missing"] and not row["initial_state_overlaps_development"]
                      and not row["initial_state_duplicate_within_test"]
                      for row in rows))
        summary = {"successes": successes, "planned_denominator": 100, "observed": len(rows),
                   "success_rate_planned": successes / 100,
                   "execution_complete": sum(bool(row.get("execution_complete")) for row in rows),
                   "paper_successes": 92, "paper_denominator": 100,
                   "success_rate_wilson95": wilson_interval(successes, 100) if comparable else None,
                   "paper_success_rate_wilson95": wilson_interval(92, 100),
                   "statistical_superiority_established": False,
                   "numerically_above_paper": comparable and successes > 92,
                   "complete_disjoint_test_evidence": comparable,
                   "comparison_is_method_only": False, "test_feedback_used_for_learning": False,
                   "rows": rows}
        write_json(self.root / "comparison.json", summary)
        return {key: value for key, value in summary.items() if key != "rows"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "probe", "generate", "evaluate", "learn", "learn-screen", "verify-skill", "freeze", "test", "status"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--test", action="store_true", help="diagnostic output under runs/test")
    parser.add_argument("--revision")
    parser.add_argument("--skill-id")
    parser.add_argument("--partition", choices=["train", "selection"], default="train")
    parser.add_argument("--seeds", help="comma-separated seeds within the selected development partition")
    parser.add_argument("--max-rounds", type=int, default=8)
    args = parser.parse_args()
    screen_seeds = None
    if args.command == "learn-screen":
        try:
            screen_seeds = [int(value) for value in args.seeds.split(",")] if args.seeds else []
        except ValueError:
            parser.error("learn-screen requires one integer training seed")
        if (len(screen_seeds) != 1 or screen_seeds[0] not in range(101, 126)
                or not 1 <= args.max_rounds <= 3 or args.partition != "train"):
            parser.error("learn-screen requires one --seeds value in 101..125, --partition train and --max-rounds 1..3")
    output = validate_output(args.output, test=args.test)
    output.mkdir(parents=True, exist_ok=True)
    # Keep a single writer across model calls and simulator processes.
    campaign_lock = (output / "driver.lock").open("a")
    try:
        fcntl.flock(campaign_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        campaign_lock.close()
        raise RuntimeError("another driver is already operating this campaign") from exc
    pilot = Pilot(args.output, args.config, test=args.test)
    if args.command == "init":
        result = read_json(pilot.root / "manifest.json")
    elif args.command == "probe":
        result = pilot.probe()
    elif args.command == "generate":
        result = {"revision_id": pilot.generate()}
    elif args.command == "evaluate":
        if not args.revision:
            parser.error("evaluate requires --revision")
        result = pilot.evaluate(args.revision, args.partition,
                                [int(x) for x in args.seeds.split(",")] if args.seeds else None)
    elif args.command == "learn-screen":
        result = pilot.learn_train_screen(args.max_rounds, screen_seeds)
    elif args.command == "learn":
        if args.max_rounds <= 0:
            parser.error("--max-rounds must be positive")
        result = pilot.learn(args.max_rounds)
    elif args.command == "verify-skill":
        if not args.skill_id:
            parser.error("verify-skill requires --skill-id")
        result = pilot.verify_skill(args.skill_id)
    elif args.command == "freeze":
        if not args.revision:
            parser.error("freeze requires --revision")
        result = pilot.freeze(args.revision)
    elif args.command == "test":
        result = pilot.test()
    else:
        result = {"manifest": read_json(pilot.root / "manifest.json"),
                  "learning": {"latest_revision_id": pilot.session.latest_revision_id,
                               "best_validated_revision_id": pilot.session.best_validated_revision_id,
                               "budget": pilot.session.budget},
                  "sealed": (pilot.root / "sealed_test.json").exists()}
    print(json.dumps(result, ensure_ascii=False, default=str, indent=2), flush=True)
    campaign_lock.close()


if __name__ == "__main__":
    main()
