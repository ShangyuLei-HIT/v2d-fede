#!/usr/bin/env python3
"""Failure-aware CaP data engine for the pinned ASPIRE Robosuite task.

The adapter keeps initial and same-episode recovery attempts in one attempt
graph, feeds public traces back to a Codex CAP agent, and writes cross-episode
RSI and fixed-family skill artifacts.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from fede.providers.base import GenerationRequest
from fede.providers.codex_cli import CodexCLIProvider
from fede.providers.reliable import ReliableProvider
from fede_runtime.permissions import information_access
from tools.fede.aspire_information import OFFLINE_CONTRACT

PAPER_ROOT = ROOT / "renference/code/ASPIRE-paper"
ASPIRE_PYTHON = ROOT / ".venv-aspire-paper/bin/python"
TASK = "two_arm_handover"
TRAIN_SEEDS = tuple(range(101, 126))
OFFICIAL_TASK_CONFIG = PAPER_ROOT / "aspire/sim/env_configs/robosuite/two_arm_handover_multimodel_aspire_traced.yaml"


def sha(value: bytes | str | dict[str, Any]) -> str:
    if isinstance(value, dict):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if isinstance(value, str):
        value = value.encode()
    return "sha256:" + hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text()) if path.is_file() else default


def official_yaml_block(name: str) -> str:
    """Read an indented literal block from the pinned ASPIRE YAML verbatim."""
    lines = OFFICIAL_TASK_CONFIG.read_text().splitlines()
    marker = f"    {name}: |"
    try:
        start = lines.index(marker) + 1
    except ValueError as exc:
        raise RuntimeError(f"official ASPIRE config is missing {name!r}") from exc
    body = []
    for line in lines[start:]:
        if line and not line.startswith("      "):
            break
        body.append(line)
    return textwrap.dedent("\n".join(body)).strip()


def parse_program(text: str) -> str:
    text = str(text).strip()
    for raw in (text, *re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict) and isinstance(value.get("program"), str):
            return value["program"].strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    if text.startswith("import ") or "get_observation(" in text:
        return text.strip()
    raise ValueError("CAP response did not contain a JSON program or Python block")


def diagnose(result: dict[str, Any], feedback: dict[str, Any] | None) -> dict[str, Any]:
    error = result.get("error") or {}
    message = str(error.get("message", error) if isinstance(error, dict) else error)
    calls = (feedback or {}).get("calls", []) if isinstance(feedback, dict) else []
    last_tool = calls[-1].get("tool") if calls and isinstance(calls[-1], dict) else None
    lower = message.lower()
    if "transport" in lower or result.get("infrastructure_failure"):
        failure_type = "infrastructure"
    elif "ik" in lower or (last_tool and "solve_ik" in last_tool):
        failure_type = "ik_or_reachability"
    elif any(token in lower for token in ("grasp", "retention", "gripper")):
        failure_type = "grasp_or_retention"
    elif any(token in lower for token in ("segment", "mask", "point")):
        failure_type = "perception_or_localization"
    elif result.get("program_ok") is False:
        failure_type = "program_execution"
    else:
        failure_type = "task_predicate"
    return {"failure_type": failure_type, "stage": last_tool or "program_end",
            "message": message[:1000], "last_tool": last_tool,
            "steps": result.get("steps_executed", 0),
            "native_success": bool(result.get("native_success")),
            "execution_complete": bool(result.get("execution_complete"))}


def outcome(result: dict[str, Any], recovery: bool) -> str:
    if result.get("native_success") is True:
        return "episode_recovery_success" if recovery else "first_success"
    return "correction_still_fail" if recovery else "complete_fail"


def mine_skills(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create bounded family contracts from public traces; never promote code."""
    families = {
        "Observe/Acquire": {"get_observation", "segment_sam3_text_prompt", "point_prompt_molmo"},
        "Navigate/Align": {"move_to_joints_both", "move_to_joints_arm0", "move_to_joints_arm1"},
        "Reach/Pose": {"solve_ik_arm0", "solve_ik_arm1", "move_to_joints_both"},
        "Contact/Hold/Release": {"open_gripper_arm0", "close_gripper_arm0", "open_gripper_arm1", "close_gripper_arm1"},
    }
    mined = []
    for family, allowed in families.items():
        source_ids, observed = [], set()
        for row in attempts:
            # Infrastructure rows stay in the immutable attempt graph, but must
            # never become policy/skill evidence.
            if row.get("infrastructure_failure"):
                continue
            used = set(row.get("public_tools", []))
            if used & allowed:
                source_ids.append(row["attempt_id"])
                observed |= used & allowed
        if not source_ids:
            continue
        skill_id = "aspire_" + re.sub(r"[^a-z0-9]+", "_", family.lower()).strip("_")
        mined.append({"skill_id": skill_id, "version": 1, "family": family,
                      "status": "under_test", "observed_tools": sorted(observed),
                      "preconditions": ["fresh RGB-D observation", "public API contract satisfied"],
                      "termination": ["fresh post-action observation", "native predicate or explicit failure code"],
                      "failure_codes": sorted({r["diagnosis"]["failure_type"] for r in attempts if r["attempt_id"] in source_ids}),
                      "source_attempt_ids": source_ids, "sample_count": len(source_ids)})
    return mined


def task_outcome_counts(rows: list[dict[str, Any]]) -> tuple[dict[str, int], int]:
    """Count the four task outcomes while reporting infra separately.

    The attempt ontology intentionally keeps four task outcomes.  A broken
    worker/source/runtime is orthogonal evidence and is therefore retained on
    the row but excluded from policy success/failure rates.
    """
    counts: dict[str, int] = {}
    infrastructure = 0
    for row in rows:
        if row.get("infrastructure_failure") or not row.get("execution_complete", True):
            infrastructure += 1
            continue
        key = str(row.get("outcome"))
        counts[key] = counts.get(key, 0) + 1
    return counts, infrastructure


def apply_skill_updates(
    skills: list[dict[str, Any]], updates: list[dict[str, Any]],
    previous: list[dict[str, Any]], source_attempt_ids: list[str],
) -> list[dict[str, Any]]:
    """Persist RSI changes as versioned under-test contracts.

    The model's proposed update is evidence, not an automatic promotion.  It
    is attached to the fixed family contract with provenance and remains
    ``under_test`` until replay/perturbation validation promotes it.
    """
    previous_by_id = {str(row.get("skill_id")): row for row in previous}
    update_by_id = {str(row.get("skill_id")): row for row in updates
                   if isinstance(row, dict) and row.get("skill_id")}
    result = []
    for skill in skills:
        sid = str(skill["skill_id"])
        prior = previous_by_id.get(sid, {})
        proposal = update_by_id.get(sid)
        version = int(skill.get("version", 1))
        if proposal and proposal.get("version") is not None:
            version = max(version, int(proposal["version"]))
        elif prior.get("version") is not None:
            version = max(version, int(prior["version"]) + 1)
        skill["version"] = version
        skill["status"] = "under_test"
        history = list(prior.get("rsi_history", []))[-7:]
        if proposal:
            entry = {"round_update": proposal.get("update", ""),
                     "source_attempt_ids": list(source_attempt_ids),
                     "version": version}
            history.append(entry)
            skill["rsi_update"] = proposal.get("update", "")
        elif prior.get("rsi_update"):
            skill["rsi_update"] = prior["rsi_update"]
        skill["rsi_history"] = history
        result.append(skill)
    known = {str(row["skill_id"]) for row in result}
    # Recovery contracts are auxiliary to the four fixed families, but are
    # still versioned and provenance-bound instead of being discarded.
    for proposal in updates:
        if not isinstance(proposal, dict) or not proposal.get("skill_id"):
            continue
        sid = str(proposal["skill_id"])
        if sid in known:
            continue
        prior = previous_by_id.get(sid, {})
        version = int(proposal.get("version", int(prior.get("version", 0)) + 1))
        result.append({
            "skill_id": sid, "version": version, "family": "Recovery",
            "status": "under_test", "observed_tools": [],
            "preconditions": ["failure diagnosis", "restored checkpoint or explicit retry budget"],
            "termination": ["explicit failure code", "native predicate"],
            "failure_codes": ["infrastructure", "task_predicate"],
            "source_attempt_ids": list(source_attempt_ids),
            "sample_count": len(source_attempt_ids),
            "rsi_update": proposal.get("update", ""),
            "rsi_history": list(prior.get("rsi_history", []))[-7:] + [{
                "round_update": proposal.get("update", ""),
                "source_attempt_ids": list(source_attempt_ids), "version": version}],
        })
    return result


class AspireDataEngine:
    def __init__(self, output: Path, *, model="gpt-6.1-sol", effort="medium", agent_profile="offline_data_engine"):
        self.root = output
        self.access = information_access(agent_profile=agent_profile)
        previous = read_json(output / "manifest.json")
        if previous is not None and previous.get("information_access") != self.access:
            raise ValueError("existing campaign information permissions differ; preserve it and use a new output directory")
        self.root.mkdir(parents=True, exist_ok=True)
        self.model, self.effort = model, effort
        self.provider = ReliableProvider(CodexCLIProvider(model_id=model, timeout_s=900),
                                         self.root / "provider_requests")
        self.official_task_prompt = official_yaml_block("prompt")
        self.official_multi_turn_prompt = official_yaml_block("multi_turn_prompt")
        self.attempts = read_json(self.root / "attempts.json", []) or []
        self.memory = read_json(self.root / "failure_memory.json", {"lessons": [], "skills": []})
        manifest = {
            "schema": "fede.aspire.data_engine.v1", "task": TASK,
            "paper_commit": "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282",
            "robosuite_commit": "97292732ed909ac3ae116579fb768607034a4dbd",
            "information_access": self.access,
            "runtime_sources": {name: sha((ROOT / name).read_bytes()) for name in (
                "tools/fede/aspire_data_engine.py", "tools/fede/aspire_native_worker.py",
                "tools/fede/aspire_information.py", "src/fede_runtime/permissions.py")},
            "official_fix_loop_source": str(PAPER_ROOT / "aspire/sim/.claude/robosuite/fix-loop"),
            "model": model, "reasoning_effort": effort,
            "official_task_config": str(OFFICIAL_TASK_CONFIG),
            "official_task_prompt_sha256": sha(self.official_task_prompt),
            "official_multi_turn_prompt_sha256": sha(self.official_multi_turn_prompt),
            "official_prompt_compatibility": {
                "task_prompt_loaded": True,
                "multi_turn_prompt_loaded": True,
                "historical_cap_run_mode": "single_program_plus_episode_recovery",
                "ensemble_and_visual_differencing": "official_harness_only; not silently claimed for CAP",
            },
            "partitions": {"train": list(TRAIN_SEEDS), "test": list(range(1, 101))},
            "episode_recovery_supported": True, "cross_episode_rsi_supported": True,
            "skill_mining_supported": True,
            "perception_note": "SAM3 service boundary uses the deployed substitute unless replaced.",
        }
        if previous is None:
            write_json(self.root / "manifest.json", manifest)
        elif any(previous.get(key) != manifest[key] for key in
                 ("model", "reasoning_effort", "runtime_sources")):
            raise ValueError("existing campaign runtime or model differs; preserve it and use a new output directory")

    def _context_docs(self) -> str:
        from tools.fede.aspire_native_worker import public_api_documentation

        api = public_api_documentation(agent_profile=self.access["agent_profile"])
        skill_root = PAPER_ROOT / "aspire/sim/.claude/robosuite/fix-loop/skills"
        skills = "\n\n".join((skill_root / name).read_text()[:12000]
                              for name in ("localize.md", "grasp.md", "transport.md", "manipulation.md"))
        return api + "\n\nOFFICIAL ASPIRE SKILLS:\n" + skills + (
            "\n\nFEDE GENERATION INFORMATION CONTRACT:\n" + OFFLINE_CONTRACT if self.access["world_fact_read"] else "")

    def call(self, prompt: str, directory: Path, *, role: str, image_paths: list[Path] | None = None) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        content = prompt
        if image_paths:
            content = [{"type": "text", "text": prompt}]
            for path in image_paths:
                mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
                content.append({"type": "image_url", "image_url": {"url":
                    f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()}})
        req = GenerationRequest(
            messages=({"role": "system", "content": self._context_docs()},
                      {"role": "user", "content": content}),
            model=self.model, temperature=1.0, max_output_tokens=20480,
            metadata={"role": role, "reasoning_effort": self.effort,
                      "information_access": self.access,
                      "thinking_type": "enabled", "response_format": "json_object"})
        write_json(directory / "request.json", req.as_dict())
        response = self.provider.generate(req)
        write_json(directory / "response.json", response.as_dict())
        return response.text

    def generate_initial(self, round_index: int) -> str:
        prompt = json.dumps({"task": TASK,
            "official_task_prompt": self.official_task_prompt,
            "official_multi_turn_prompt": self.official_multi_turn_prompt,
            "information_access": self.access,
            "goal": "Generate one complete native-action Python program for two-arm hammer handover.",
            "official_fix_loop": "Use incremental observation, robust perception, staged bimanual motion, and fresh feedback.",
            "failure_memory": self.memory,
            "required_output": {"program": "complete Python source", "hypothesis": "short"}}, ensure_ascii=False)
        return parse_program(self.call(prompt, self.root / f"round-{round_index:03d}/generation", role="initial_cap"))

    def generate_recovery(self, parent: dict[str, Any], round_index: int) -> str:
        program_path = Path(parent.get("program_path", ""))
        if not program_path.is_file():
            raise ValueError("recovery requires the complete executable parent program")
        parent_bytes = program_path.read_bytes()
        base_hash = sha(parent_bytes)
        if base_hash != parent.get("program_hash") or parent.get("source_sha256", base_hash) != base_hash:
            raise ValueError("recovery parent source hash mismatch")
        parent_source = parent_bytes.decode("utf-8")
        feedback = read_json(Path(parent["public_feedback_path"]), {}) or {}
        generation = (read_json(Path(parent["generation_feedback_path"]), {}) if
            self.access["world_fact_read"] and parent.get("generation_feedback_path") else {})
        images = sorted({Path(path).resolve() for path in feedback.get("images", {}).values()
                         if isinstance(path, str) and Path(path).is_file()
                         and Path(path).resolve().is_relative_to(program_path.resolve().parent)})
        selected = [images[index] for index in sorted({0, len(images) // 2, len(images) - 1})] if images else []
        matrix = [row for row in self.attempts if row.get("program_hash") == base_hash]
        manifest = read_json(self.root / "manifest.json", {}) or {}
        prompt = json.dumps({"task": TASK, "mode": "episode_recovery",
            "official_task_prompt": self.official_task_prompt,
            "official_multi_turn_prompt": self.official_multi_turn_prompt,
            "parent_attempt_id": parent["attempt_id"], "failure": parent["diagnosis"],
            "parent_program": {"source": parent_source, "base_hash": base_hash,
                "source_path": str(program_path.resolve()), "runtime_dependencies": manifest.get("runtime_sources", {})},
            "same_program_development_results": matrix,
            "successful_seed_constraints": sorted({row["seed"] for row in matrix if row.get("native_success")}),
            "attached_image_paths": [str(path) for path in selected],
            "information_access": self.access, "generation_feedback": generation,
            "public_feedback": {"stdout": feedback.get("stdout", "")[-8000:],
                                "stderr": feedback.get("stderr", "")[-8000:],
                                "calls": feedback.get("calls", [])[-30:]},
            "instruction": "Continue from the restored failed physical state. Do not reset or claim success without a fresh predicate. "
                + (OFFLINE_CONTRACT if self.access["world_fact_read"] else "Use robot knowledge only; world-fact tools are unavailable."),
            "required_output": {"program": "recovery Python source", "hypothesis": "failure-specific"}}, ensure_ascii=False)
        return parse_program(self.call(prompt, self.root / f"round-{round_index:03d}/recovery-{parent['attempt_id']}",
            role="episode_recovery", image_paths=selected))

    def execute(self, source: str, seed: int, *, round_index: int, kind: str,
                parent: dict[str, Any] | None = None) -> dict[str, Any]:
        if kind == "recovery" and (parent is None or not parent.get("checkpoint_path")):
            raise ValueError("checkpoint recovery requires a concrete parent checkpoint; fresh reset is a new root")
        ordinal = len(self.attempts) + 1
        aid = f"r{round_index:03d}-s{seed}-a{ordinal:04d}"
        directory = self.root / f"round-{round_index:03d}" / "attempts" / aid
        physical_episode_id = (parent.get("physical_episode_id", parent["episode_id"]) if parent else
                               f"{TASK}:{seed}:round-{round_index:03d}:{aid}")
        request = {"physical_episode_id": physical_episode_id,
                   "task": TASK, "seed": seed, "source": source, "max_steps": 5000,
                   **{k: self.access[k] for k in ("agent_profile", "program_privilege", "prompt_privilege")},
                   "capture_videos": True, "attempt_kind": kind,
                   "parent_attempt_id": parent["attempt_id"] if parent else None}
        if parent and parent.get("checkpoint_path"):
            request["resume_from"] = parent["checkpoint_path"]
            request["resume_parent_program_sha256"] = parent["program_hash"]
        request_path = directory / "launch_request.json"
        write_json(request_path, request)
        # This survives a native-worker crash before result.json is written.
        write_json(directory / "attempt_registration.json", {
            "schema": "fede.aspire.attempt_registration.v1", "attempt_id": aid,
            "seed": seed, "round": round_index, "attempt_kind": kind,
            "source_sha256": sha(source), "parent_attempt_id": request["parent_attempt_id"],
            "state": "submitted", "worker_timeout_seconds": getattr(self, "worker_timeout_s", 1100.),
        })
        (directory / "registered_source.py").write_bytes(source.encode("utf-8"))
        command = [str(ASPIRE_PYTHON), str(ROOT / "tools/fede/aspire_native_worker.py"),
                   "--request", str(request_path), "--output", str(directory)]
        from fede.eal.scenes.native import supervise_process
        started = time.monotonic()
        returncode, timed_out, supervisor_error = None, False, None
        try:
            returncode, timed_out = supervise_process(command, output=directory,
                deadline=started + getattr(self, "worker_timeout_s", 1100.),
                log_name="launcher.log", cwd=ROOT)
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno == 122:
                raise  # Stop affected writes/dispatch on Public quota exhaustion.
            supervisor_error = {"type": type(exc).__name__, "message": str(exc)}
        last_tick = None
        native_path = directory / "host/trajectory.jsonl"
        if native_path.is_file():
            with native_path.open() as handle:
                for line in handle:
                    try:
                        last_tick = json.loads(line)["step"]
                    except (json.JSONDecodeError, KeyError):
                        continue  # A torn final append never invents an extra tick.
        termination = {"schema": "fede.aspire.supervisor_termination.v1", "attempt_id": aid,
            "worker_returncode": returncode, "timed_out": timed_out,
            "wall_seconds": time.monotonic() - started, "last_reliable_tick": last_tick,
            "supervisor_error": supervisor_error, "result_present": (directory / "result.json").is_file(),
            "termination_reason": "worker_timeout" if timed_out else "supervisor_error" if supervisor_error else "worker_exit"}
        write_json(directory / "termination_receipt.json", termination)
        worker_log = directory / "launcher.log"
        stderr_tail = worker_log.read_bytes()[-1000:].decode("utf-8", errors="replace") if worker_log.is_file() else ""
        result = read_json(directory / "result.json", {"execution_complete": False,
                                                         "infrastructure_failure": True,
                                                         "steps_executed": last_tick or 0,
                                                         "error": {"message": termination["termination_reason"] + ": " + stderr_tail}})
        feedback_path = directory / "public_feedback.json"
        feedback = read_json(feedback_path, {}) or {}
        diagnosis = diagnose(result, feedback)
        tools = sorted({str(c.get("tool")) for c in feedback.get("calls", []) if isinstance(c, dict)})
        row = {"schema": "fede.aspire.attempt.v1", "attempt_id": aid,
               "parent_attempt_id": parent["attempt_id"] if parent else None,
               "episode_id": f"{TASK}:{seed}:round-{round_index:03d}",
               "physical_episode_id": physical_episode_id,
               "recovery_mode": "checkpoint_branch" if kind == "recovery" else "none",
               "recovery_initial_observation": result.get("recovery_initial_observation"),
               "checkpoint_binding": result.get("checkpoint_binding"),
               "checkpoint_id": parent.get("checkpoint_id_out") if parent else None,
               "attempt_kind": kind, "seed": seed, "round": round_index,
               "model_id": self.model, "generator_version": sha(source),
               "program_hash": sha(source), "program_path": str(directory / "program.py"),
               "public_feedback_path": str(feedback_path), "checkpoint_path": result.get("checkpoint_path"),
               "generation_feedback_path": result.get("generation_feedback_path"),
               "information_access": self.access, "privileged_access": result.get("privileged_access", []),
               **{k: self.access[k] for k in ("agent_profile", "program_privilege", "prompt_privilege")},
               "checkpoint_id_out": result.get("checkpoint_id"), "native_success": bool(result.get("native_success")),
               "execution_complete": bool(result.get("execution_complete")),
               "infrastructure_failure": bool(result.get("infrastructure_failure")),
               "steps_executed": int(result.get("steps_executed", 0) or 0),
               "outcome": outcome(result, recovery=kind == "recovery"), "diagnosis": diagnosis,
               "public_tools": tools, "source_sha256": sha(source), "worker_returncode": returncode,
               "supervisor_termination": termination}
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "program.py").write_text(source)
        write_json(directory / "attempt.json", row)
        self.attempts.append(row)
        write_json(self.root / "attempts.json", self.attempts)
        with (self.root / "attempt_graph.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def cross_episode_rsi(self, round_index: int) -> dict[str, Any]:
        recent = [row for row in self.attempts if row["round"] == round_index]
        candidate_skills = mine_skills(self.attempts)
        summaries = [{"attempt_id": r["attempt_id"], "kind": r["attempt_kind"],
                      "outcome": r["outcome"], "diagnosis": r["diagnosis"],
                      "tools": r["public_tools"], "generation_feedback":
                        read_json(Path(r["generation_feedback_path"]), {}) if
                        self.access["world_fact_read"] and r.get("generation_feedback_path") else {}} for r in recent
                     if not r.get("infrastructure_failure") and r.get("execution_complete", True)]
        infrastructure = [{"attempt_id": r["attempt_id"], "diagnosis": r["diagnosis"]}
                          for r in recent
                          if r.get("infrastructure_failure") or not r.get("execution_complete", True)]
        prompt = json.dumps({"task": TASK, "mode": "cross_episode_rsi",
            "official_task_prompt": self.official_task_prompt,
            "official_multi_turn_prompt": self.official_multi_turn_prompt,
            "attempts": summaries, "infrastructure_attempts": infrastructure,
            "previous_memory": self.memory,
            "candidate_skills": candidate_skills,
            "instruction": "Diagnose repeated failures and propose bounded prompt/template/lesson changes for the next round. Do not edit the frozen grader or success predicate.",
            "required_output": {"lessons": ["scoped lesson objects"], "prompt_addendum": "text", "skill_updates": "list"}}, ensure_ascii=False)
        text = self.call(prompt, self.root / f"round-{round_index:03d}/rsi", role="cross_episode_rsi")
        try:
            update = json.loads(text)
        except json.JSONDecodeError:
            update = {"lessons": [], "prompt_addendum": text[:10000], "skill_updates": []}
        update["round"] = round_index
        update["attempt_ids"] = [r["attempt_id"] for r in recent]
        skills = apply_skill_updates(
            candidate_skills, update.get("skill_updates", []),
            self.memory.get("skills", []), update["attempt_ids"],
        )
        update["mined_skills"] = skills
        write_json(self.root / f"round-{round_index:03d}/rsi/update.json", update)
        self.memory.setdefault("rounds", []).append(update)
        self.memory["lessons"] = (self.memory.get("lessons", []) + list(update.get("lessons", [])))[-32:]
        self.memory["skills"] = skills
        write_json(self.root / "failure_memory.json", self.memory)
        write_json(self.root / f"round-{round_index:03d}/skills.json", skills)
        return update

    def run(self, *, rounds: int, seeds: list[int]) -> dict[str, Any]:
        if any(seed not in TRAIN_SEEDS for seed in seeds):
            raise ValueError("ASPIRE data-engine train seeds must be 101..125")
        round_summaries = []
        start_round = max((int(row.get("round", 0)) for row in self.attempts), default=0) + 1
        for round_index in range(start_round, start_round + rounds):
            source = self.generate_initial(round_index)
            current = []
            for seed in seeds:
                parent = self.execute(source, seed, round_index=round_index, kind="initial")
                current.append(parent)
                if (not parent["native_success"] and parent["execution_complete"]
                        and parent.get("checkpoint_path")):
                    recovery_source = self.generate_recovery(parent, round_index)
                    recovery = self.execute(recovery_source, seed, round_index=round_index,
                                            kind="recovery", parent=parent)
                    current.append(recovery)
            update = self.cross_episode_rsi(round_index)
            counts, infrastructure_count = task_outcome_counts(current)
            round_summaries.append({"round": round_index,
                                    "attempt_ids": [row["attempt_id"] for row in current],
                                    "outcomes": counts,
                                    "infrastructure_attempts": infrastructure_count,
                                    "rsi_update": update})
            write_json(self.root / "round_summaries.json", round_summaries)
        return {"status": "completed", "rounds": round_summaries,
                "attempt_count": len(self.attempts), "skills": self.memory.get("skills", [])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "status"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seeds", default="101,102,103")
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--agent-profile", choices=("offline_data_engine", "online_runtime"), default="offline_data_engine")
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps({"attempts": len(read_json(args.output / "attempts.json", [])),
            "memory": read_json(args.output / "failure_memory.json", {})}, ensure_ascii=False, indent=2))
        return 0
    engine = AspireDataEngine(args.output, model=args.model, effort=args.reasoning_effort, agent_profile=args.agent_profile)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    print(json.dumps(engine.run(rounds=args.rounds, seeds=seeds), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
