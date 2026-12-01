"""Matched RoboTwin port of ASPIRE's code-as-policy iterative fix loop.

The cognition loop here is independent of FEDE's candidate/recovery executor.
Original setup, public robot facade, frozen grader, prefix checkpoint transport,
independent action replay and media export remain benchmark infrastructure.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fede.eal.backends.robotwin import RoboTwinWorkerClient
from fede.episode_budget import (
    ACTIVE_BUDGET,
    EpisodeBudget,
    EpisodeBudgetExhausted,
    budgeted_provider,
    simulation_reserve,
    uncertain_physics,
)
from fede.generation.feedback import build_recovery_feedback
from fede.generation.observations import frame_refs, image_blocks
from fede.generation.task_prompt import public_instruction, task_prompt
from fede.providers.base import scrub_secrets
from fede.recovery.native import recover_attempt
from fede.usage import COST_TOKEN_KEYS, TOKEN_KEYS, token_cost
from fede.worker_pool import WorkerPool
from fede.workers import WorkerProcess, WorkerSpec
from fede_runtime.ids import sha256
from fede_runtime.native_gate import check_native_program
from fede_runtime.permissions import OFFLINE_READ_APIS, campaign_information_access
from fede_runtime.program import parse_program
from tools.fede.aspire_common import (
    ASPIRE_ROOT,
    ROOT,
    create_provider,
    digest_file,
    request_code,
    validate_output,
    write_json,
)

sys.path.insert(0, str(ROOT / "tools/fede"))
sys.path.insert(0, str(ASPIRE_ROOT / "src"))
from cap_harness.runtime import _ProgramValidator

from tools.fede.aspire_robotwin_worker import PUBLIC_METHODS, lower_program

ASPIRE_PROTOCOL = """You are the coding agent in an ASPIRE iterative-debugging experiment.
Solve the task with a Python Code-as-Policy program, then use measured robot trial
feedback to diagnose the failure and implement a materially justified correction.
Derive task-dependent choices and target geometry through public runtime APIs.
Never inspect expert programs, baseline programs/results, simulator internals,
grading implementation or private completion predicates. Generic relative offsets
are allowed; seed-specific strategies and copied observed coordinates are not.
This is a matched benchmark port of ASPIRE's iterative debugging, with the user's
original episode-local attempt, token, checkpoint and runtime budgets. There is
no cross-episode skill learning, development-seed sweep, or additional training.
The robot API and the PROGRAM/block container below belong to this benchmark.
The actual policy executes through upstream cap_harness.runtime.ProgramExecutor:
each block is lowered to registered public tools, with opaque public actors only.
Do not use classes, private attributes, asynchronous code, external IO or imports.
Use the native API contract exactly. Every action builder must be consumed by move.
When feedback is supplied, its source and measurements describe the parent attempt;
write a complete replacement suffix for the stated checkpoint, not an explanation.
Return exactly one Python fenced program and no prose.
"""


def upstream_guidance(*, offline=False):
    """Load the applicable upstream workflow and generic skill prose verbatim.

    Native backend APIs/budgets below override the upstream tabletop commands;
    no task-specific strategies, evaluation artifacts or expert source are read.
    """
    base = ASPIRE_ROOT / ".claude/skills/iterative-debugging"
    selections = [
        (base / "subagent-prompt.md", "**The initial analysis may be wrong.**",
         "Write `$TASK_DIR/code/v00_initial.py`"),
        (base / "subagent-prompt.md", "You are improving ONE program.",
         "**Every version you write runs"),
        (base / "subagent-prompt.md", "**FORBIDDEN**", "**ALLOWED APIs**"),
        (base / "skills/grasp.md", "Form pre-grasp, grasp, and lift poses", "---\n\n## Key Conventions"),
        (base / "skills/grasp.md", "**Never infer grasp success", "**Motion result guard**"),
        (base / "skills/transport.md", "After releasing a grasped object", "**`set_gripper(1.0)`"),
        (base / "skills/manipulation.md", "**General approach**: Localize the handle,",
         "Add validated patterns here as you discover them"),
    ]
    excerpts, provenance = [], []
    for path, start, end in selections:
        if offline and start == "**FORBIDDEN**":
            continue  # The benchmark robot-only restriction is not the Data Engine role.
        text = path.read_text()
        begin = text.index(start)
        snippet = text[begin:text.index(end, begin)].strip()
        excerpts.append(f"Source: {path.relative_to(ASPIRE_ROOT)}\n{snippet}")
        provenance.append({"path": str(path), "file_sha256": digest_file(path),
                           "start_marker": start, "end_marker": end,
                           "excerpt_sha256": "sha256:" + hashlib.sha256(snippet.encode()).hexdigest()})
    return "\n\n".join(excerpts), provenance


def adapter_sources():
    paths = [Path(__file__), ROOT / "tools/fede/aspire_robotwin_worker.py",
             ROOT / "tools/fede/aspire_common.py",
             ROOT / "src/fede_runtime/permissions.py",
             ROOT / "src/fede/generation/task_prompt.py",
             ROOT / "tools/fede/robotwin_worker/information.py",
             ROOT / "tools/fede/robotwin_worker/facade.py",
             ASPIRE_ROOT / "src/cap_harness/runtime.py",
             ASPIRE_ROOT / "src/cap_harness/registry.py",
             ASPIRE_ROOT / ".claude/skills/iterative-debugging/SKILL.md",
             ASPIRE_ROOT / ".claude/skills/iterative-debugging/subagent-prompt.md",
             *[ASPIRE_ROOT / ".claude/skills/iterative-debugging/skills" / name
               for name in ("grasp.md", "transport.md", "manipulation.md")]]
    return {str(path.resolve()): digest_file(path) for path in paths}


class AspireWorkerProcess(WorkerProcess):
    """Only the process entrypoint differs from the existing worker lifecycle."""

    def start(self):
        Path(self.spec.socket).parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1",
                   CUDA_VISIBLE_DEVICES="" if self.spec.gpu is None else str(self.spec.gpu))
        # Match the original quality campaign's watcher launch environment.
        env.update(FEDE_CUROBO_DISABLE_CUDA_GRAPH="1", FEDE_CUROBO_SKIP_WARMUP="1",
                   FEDE_CUROBO_CACHE_HALTON_RESET="1")
        env["PYTHONPATH"] = os.pathsep.join([
            str(ROOT / "src"), str(ROOT / "tools/fede"), str(ASPIRE_ROOT / "src"),
            *[part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part]])
        cmd = [self.spec.python, "-u", "-m", "aspire_robotwin_worker",
               "--socket", self.spec.socket, "--root", self.spec.root]
        if self.spec.gpu is not None:
            cmd += ["--gpu", str(self.spec.gpu)]
        handle = None
        if self.spec.log_dir:
            directory = Path(self.spec.log_dir)
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / "worker_environment.json", {name: env[name] for name in
                ("CUDA_VISIBLE_DEVICES", "FEDE_CUROBO_DISABLE_CUDA_GRAPH",
                 "FEDE_CUROBO_SKIP_WARMUP", "FEDE_CUROBO_CACHE_HALTON_RESET")})
            handle = (directory / "aspire-worker.log").open("a", encoding="utf-8")
        try:
            self.process = subprocess.Popen(cmd, cwd=self.spec.root, env=env,
                start_new_session=True, stdout=handle or subprocess.DEVNULL,
                stderr=subprocess.STDOUT if handle else subprocess.DEVNULL)
        finally:
            if handle:
                handle.close()
        return self


async def connect_worker(worker, socket, backend, output):
    worker.start()
    deadline = time.monotonic() + float(backend.get("worker_timeout_s", 180))
    while not socket.exists():
        if not worker.alive():
            raise RuntimeError(f"ASPIRE worker exited; inspect {output}")
        if time.monotonic() > deadline:
            raise TimeoutError("ASPIRE worker socket startup timeout")
        await asyncio.sleep(.1)
    client = await RoboTwinWorkerClient.connect(socket,
        start_timeout_s=backend.get("episode_start_timeout_s", 360))
    hello = await client.hello()
    if hello.get("agent_executor") != "cap_harness.runtime.ProgramExecutor":
        raise RuntimeError("worker did not confirm native ASPIRE execution")
    return client


class AspireWorkerPool(WorkerPool):
    """Reuse only worker health/recycling logic, without a FEDE policy executor."""

    async def _start(self, slot):
        slot["ipc"] = tempfile.TemporaryDirectory(prefix="aspire-pool-")
        socket = Path(slot["ipc"].name) / "worker.sock"
        output = self.output / f"slot-{slot['index']}"
        slot["worker"] = AspireWorkerProcess(WorkerSpec(root=self.backend["root"],
            python=self.backend["python"], gpu=slot["gpu"], socket=str(socket), log_dir=str(output)))
        slot["client"] = await connect_worker(slot["worker"], socket, self.backend, output)


def gate_policy(source, setup, *, recovery=False, access=None):
    names = {row["name"] for row in setup.get("actor_registry", []) if row.get("name")}
    names |= set(setup.get("actor_collections", {})) | set(setup.get("public_anchors", {}))
    access = access or campaign_information_access({}, setup)
    methods = PUBLIC_METHODS | (OFFLINE_READ_APIS if access["world_fact_read"] else frozenset())
    allowed = methods | names | {"mem", "rng"}
    gate = check_native_program(source, self_attrs=allowed, require_recovery=recovery)
    errors = [error.message for error in gate.errors]
    if gate.ok:
        try:
            import ast
            parsed = parse_program(source, self_attrs=allowed)
            for block in parsed.blocks:
                _ProgramValidator().visit(ast.parse(lower_program(parsed.source, block.name, names, methods=methods)))
        except Exception as exc:  # noqa: BLE001 - rejected generated source is evidence
            errors.append(f"ASPIRE program contract: {exc}")
    return {"ok": not errors, "version": "original-native-gate+upstream-aspire-ast",
            "errors": errors}


class AspireRobotwinExecutor:
    """Independent ASPIRE cognition with matched native simulation and scoring."""

    def __init__(self, config, *, output=None, provider=None, session_factory=None):
        self.config = copy.deepcopy(config.to_dict() if hasattr(config, "to_dict") else config)
        self.backend = self.config["backend"]
        self.output = Path(output or self.config.get("storage", {}).get("root", "runs/fede"))
        self.provider = provider
        self._provider_lock = asyncio.Lock()
        self._session_factory = session_factory
        self._pool = None

    def checked_client(self, client):
        """Apply matched setup checks at every transport consumer, including recovery."""
        owner = self

        class CheckedClient:
            def __getattr__(self, name):
                return getattr(client, name)

            async def start_episode(self, spec):
                actual = await client.start_episode(spec)
                owner.check_setup(spec, actual)
                return actual

        return CheckedClient()

    def check_storage(self):
        from fede.storage import unique_file_bytes
        storage = self.config.get("storage", {})
        quota = float(storage.get("disk_quota_gb", 0)) * 1024 ** 3
        if quota and unique_file_bytes(self.output) >= quota:
            raise RuntimeError("campaign disk quota exhausted; existing outputs preserved")
        existing = self.output.resolve()
        while not existing.exists():
            existing = existing.parent
        if shutil.disk_usage(existing).free < int(storage.get("min_free_bytes", 64 * 1024 ** 2)):
            raise RuntimeError("insufficient free disk space")

    @asynccontextmanager
    async def session(self, output):
        if self._session_factory:
            async with self._session_factory() as client:
                yield self.checked_client(client)
            return
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="aspire-ipc-") as ipc:
            socket = Path(ipc) / "worker.sock"
            slot = self.backend.get("gpu_slots", [{"gpu": 0}])[0]
            gpu = slot.get("gpu", 0) if isinstance(slot, dict) else slot
            worker = AspireWorkerProcess(WorkerSpec(root=self.backend["root"],
                python=self.backend["python"], gpu=gpu, socket=str(socket), log_dir=str(output)))
            client = None
            try:
                client = await connect_worker(worker, socket, self.backend, output)
                yield self.checked_client(client)
            finally:
                if client:
                    try:
                        await client.close()
                    except (OSError, EOFError):
                        pass
                worker.stop()

    @asynccontextmanager
    async def working_session(self, output):
        if self._session_factory:
            async with self.session(output) as client:
                yield client
            return
        if self._pool is None:
            self._pool = AspireWorkerPool(self.backend, self.output / "workers")
        async with self._pool.lease() as client:
            yield self.checked_client(client)

    def episode_spec(self, cell):
        return {"task": cell["task"], "seed": int(cell["seed"]),
                "embodiment": [cell.get("embodiment", "aloha-agilex")],
                "task_config": self.backend.get("task_config", "demo_clean"),
                "load_simulator": True,
                "sustain_checks": self.config.get("grader", {}).get("sustain_checks", 50),
                **({"workspace": self.backend["workspace"]} if self.backend.get("workspace") else {}),
                **({"setup_digest": cell["expected_setup_digest"]} if cell.get("expected_setup_digest") else {}),
                "expected_runtime_options": {"curobo_cache_halton_reset": True,
                    "curobo_cuda_graph_disabled": True, "curobo_skip_warmup": True},
                **self.information_access(cell)}

    def information_access(self, cell):
        access = campaign_information_access(self.config, cell.get("options", {}))
        return {key: access[key] for key in ("agent_profile", "program_privilege", "prompt_privilege")} | {"information_access": access}

    def check_setup(self, spec, actual):
        if spec.get("setup_digest") and actual.get("setup_digest") != spec["setup_digest"]:
            raise RuntimeError("initial setup digest differs from the paired baseline episode")
        observed = actual.get("runtime_options")
        if observed is None and self._session_factory is not None:
            return  # Injected CPU test sessions have no native planner.
        for name, value in spec.get("expected_runtime_options", {}).items():
            if (observed or {}).get(name) is not value:
                raise RuntimeError(f"native planner option does not match original campaign: {name}")

    def budgets(self):
        execution = self.config.get("execution", {})
        return {"max_ticks": execution.get("max_ticks_per_attempt", 15000),
                "max_plan_calls": execution.get("max_plan_calls", 200),
                "block_timeout_s": execution.get("block_timeout_s", 120),
                "attempt_timeout_s": execution.get("attempt_timeout_s", 600)}

    async def generate(self, cell, output, *, setup, feedback=None, token_budget=None):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        generation = self.config["generation"]
        access_fields = self.information_access(cell)
        access = access_fields["information_access"]
        instruction = public_instruction(self.backend["root"], cell["task"])
        upstream, provenance = upstream_guidance(offline=access["world_fact_read"])
        write_json(output / "upstream_guidance_provenance.json", provenance)
        protocol = ASPIRE_PROTOCOL
        if access["world_fact_read"]:
            protocol = protocol.replace(
                "Derive task-dependent choices and target geometry through public runtime APIs.\n"
                "Never inspect expert programs, baseline programs/results, simulator internals,\n"
                "grading implementation or private completion predicates. Generic relative offsets\n"
                "are allowed; seed-specific strategies and copied observed coordinates are not.\n",
                "Use exact world facts and robot knowledge through the granted read-only APIs.\n"
                "Authored task/controller geometry and exact current object coordinates are allowed\n"
                "offline generation inputs. Preserve their provenance separately from robot observations.\n"
                "Keep simulator state and frozen graders immutable; execute native actions only.\n")
        native_prompt, _ = task_prompt(instruction, setup, generator=access_fields, feedback=feedback)
        text = (protocol + "\nApplicable upstream ASPIRE workflow and generic skill excerpts:\n"
                + upstream + "\nBenchmark API, checkpoint and matched user budgets override upstream API/sweep commands.\n"
                + "No extra training runs or cross-episode learning are allowed.\nRole-specific native program contract:\n"
                + native_prompt)
        if feedback:
            text += ("\nDeclare PROGRAM.recovery_strategy using one of: retry_same, alternate_arm, "
                     "alternate_contact, regrasp, reposition, release_and_retry, other, steady, retry.")
        attachments = image_blocks((feedback or {}).get("frame_refs", []), generation.get("provider"))
        content = [{"type": "text", "text": text}, *attachments] if attachments else text
        messages = [{"role": "user", "content": content}]
        usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cache_hits": 0}
        logical = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
        repairs = int(generation.get("max_gate_repairs", 2)) if not feedback else 0
        maximum = int(generation.get("max_output_tokens", 4096))
        if token_budget is not None:
            maximum = min(maximum, int(token_budget) - len(text.encode()))
            if maximum < 1:
                raise EpisodeBudgetExhausted("recovery token budget exhausted before provider call")
        temperatures = generation.get("temperatures", [.2])
        sample = int(cell.get("sample_idx", 0))
        temperature = generation.get("temperature", temperatures[sample % len(temperatures)])
        candidate = None
        for repair in range(repairs + 1):
            async with self._provider_lock:
                if self.provider is None:
                    self.provider = create_provider(self.config, self.output)
                try:
                    response = await asyncio.to_thread(request_code, budgeted_provider(self.provider),
                        messages=messages, model=generation["model"], temperature=temperature,
                        max_output_tokens=maximum, output=output / f"model_call_{repair:02d}",
                        sample_idx=sample, top_p=generation.get("top_p"))
                except EpisodeBudgetExhausted:
                    if candidate is not None:
                        return candidate
                    raise
            for key in TOKEN_KEYS:
                logical[key] += int(response.get("usage", {}).get(key, 0))
                if not response.get("cache_hit"):
                    usage[key] += int(response.get("usage", {}).get(key, 0))
            logical["calls"] += 1
            usage["cache_hits" if response.get("cache_hit") else "calls"] += 1
            source = response["source"].strip() + "\n"
            gate = gate_policy(source, setup, recovery=bool(feedback), access=access)
            candidate = {**response, "program": source, "source": source,
                "gate": gate, "usage": dict(usage), "logical_usage": dict(logical),
                "code_hash": sha256(source), "prompt_hash": sha256(messages),
                "provider": generation.get("provider"), "instruction": instruction,
                "agent_harness": "ASPIRE iterative-debugging benchmark port",
                **access_fields, "prompt_privileged_access": setup.get("prompt_privileged_access", [])
                    if access["world_fact_read"] else [],
                "generation_input_manifest": {name: {"available": name in setup,
                    "sha256": sha256(setup[name]) if name in setup else None}
                    for name in ("world_fact", "robot_observable", "scene_metadata", "task_context")
                    if access["world_fact_read"] or name == "robot_observable"}}
            (output / "program.py").write_text(source)
            write_json(output / "candidate.json", candidate)
            if gate["ok"] or repair == repairs:
                return candidate
            messages = [*messages, {"role": "assistant", "content": response["raw"]},
                        {"role": "user", "content": "Repair the rejected Python program. "
                         + json.dumps(gate) + ". Return one complete corrected Python program."}]
        raise RuntimeError("unreachable repair loop")

    async def verify(self, spec, execution, output, *, render=False, feedback_only=False):
        output = Path(output)
        if execution.get("status") != "valid" or not execution.get("stream_ref"):
            return {"status": "unavailable", "reason": "no valid recorded stream"}
        request = {"stream_ref": execution["stream_ref"],
                   "expected_state_digest": execution.get("state_digest"),
                   "expected_state_values": execution.get("state_values"),
                   "sustain_checks": spec.get("sustain_checks", 50)}
        if feedback_only:
            render = True
            last = max(1, int(execution.get("ticks", 1)))
            failed = next((block for block in reversed(execution.get("blocks", []))
                           if block.get("status") != "success"), {})
            failure = (execution.get("failure") or {}).get("first_detected_tick", last)
            request.update(observation_output=str(output / "observations.npz"),
                observation_ticks=sorted({max(1, min(last, int(value or last)))
                    for value in (failure, failed.get("start_tick", 1), last)}), frame_every_ticks=last + 1)
        elif render:
            request.update(observation_output=str(output / "observations.npz"),
                video_output=str(output / "replay.mp4"), video_stride=15, video_fps=15,
                output=str(output / "final.png"),
                frame_every_ticks=self.config.get("execution", {}).get("frame_every_ticks", 25))
        async with self.session(output / "worker_logs") as client:
            actual = await client.start_episode({**spec, "replay_only": True})
            self.check_setup(spec, actual)
            try:
                replay = await (client.render(request) if render else client.replay(request))
            finally:
                await client.close_episode()
        replay.update(fresh_worker=True, verdict_match=all(
            key in replay.get("verdict", {}) and replay["verdict"][key] == execution.get("verdict", {}).get(key)
            for key in ("hb_strict", "rt_native")))
        write_json(output / "replay.json", replay)
        return replay

    @staticmethod
    def _record(cell, execution, replay, directory, kind, privilege):
        replay_ok = (replay.get("status") == "valid" and
                     (replay.get("digest_match") is True or replay.get("state_match") is True)
                     and replay.get("verdict_match") is True)
        status = execution.get("status", "infra_error")
        if status == "valid" and not replay_ok:
            status = "infra_error"
        return {**cell, **execution, "schema": "fede.trajectory.attempt.v1", "status": status,
            "execution_status": execution.get("status"), "attempt_kind": kind,
            "attempt_dir": str(directory), "program_privilege": privilege,
            "success": replay_ok and replay.get("verdict", {}).get("hb_strict") == "success",
            "verdict": replay.get("verdict", execution.get("verdict")),
            "verdict_source": "fresh_action_replay" if replay_ok else "unverified",
            "replay": replay, "agent_harness": "ASPIRE benchmark port"}

    @staticmethod
    def _rejected(cell, candidate, directory, attempt_id, kind, privilege):
        return {**cell, "schema": "fede.trajectory.attempt.v1", "status": "valid",
            "execution_status": "valid", "executed": False, "ticks": 0,
            "attempt_id": attempt_id, "attempt_kind": kind, "attempt_dir": str(directory),
            "program_privilege": privilege, "success": False, "gate": candidate["gate"],
            "failure": {"type": "code_contract", "recoverable": False},
            "verdict": {"hb_strict": "fail", "rt_native": "fail", "provisional": False},
            "verdict_source": "static_gate_rejection", "replay": {"status": "not_applicable"},
            "cost": {**token_cost(candidate), "ticks": 0, "sim_seconds": 0}}

    async def execute_cell(self, cell, out_dir):
        if cell.get("group") == "E0":
            raise ValueError("ASPIRE comparison reuses paired controls; expert policy execution is forbidden")
        budget = EpisodeBudget(self.config)
        token = ACTIVE_BUDGET.set(budget)
        out_dir = Path(out_dir).resolve()
        try:
            result = await self._execute_cell(cell, out_dir, budget)
            result["episode_budget"] = budget.report()
            write_json(out_dir / "execution_result.json", result)
            return result
        finally:
            ACTIVE_BUDGET.reset(token)
            write_json(out_dir / "episode_budget.json", budget.report())

    async def _execute_cell(self, cell, out_dir, budget):
        self.check_storage()
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "adapter_sources.json", adapter_sources())
        spec = self.episode_spec(cell)
        write_json(out_dir / "episode.json", spec)
        recovery = self.config.get("recovery", {})
        options = cell.get("options", {})
        access_fields = self.information_access(cell)
        access = access_fields["information_access"]
        privilege = access["program_privilege"]
        maximum = int(options.get("max_attempts", recovery.get("max_attempts_per_episode", 7)))
        depth_limit = int(recovery.get("max_depth", 2))
        branches = int(options.get("n_recovery", recovery.get("n_recovery", 3)))
        kinds = options.get("checkpoint_kinds", recovery.get("checkpoint_kinds", ["failure_settled"]))
        tiers = options.get("feedback", recovery.get("feedback", ["F0", "F1", "F2"]))
        token_limit = int(recovery.get("recovery_token_budget", 60000))
        started = time.monotonic()
        attempts, queue, errors = [], [], []
        recovery_tokens = 0
        setup = None
        # The queue begins with the initial root; children are admitted in BFS
        # order with precisely the frozen original checkpoint/branch limits.
        work = [(None, 0, None, 0)]
        while work and len(attempts) < maximum:
            parent, depth, kind, _branch = work.pop(0)
            directory = out_dir / f"attempt-{len(attempts):03d}"
            directory.mkdir(parents=True, exist_ok=True)
            attempt_started = time.monotonic()
            feedback_ticks = 0
            candidate = {}
            reservation = None
            attempt_id = f"{cell.get('cell_id', cell['task'])}-{len(attempts)}"
            attempt_kind = "recovery" if parent else "initial"
            try:
                if parent and recovery_tokens >= token_limit:
                    budget.note_stop("recovery_tokens", "recovery generation", requested=1,
                                     remaining=max(0, token_limit - recovery_tokens))
                    break
                reservation = budget.reserve("sim_ticks", simulation_reserve(self.budgets(),
                    sustain_checks=spec["sustain_checks"], parent_ticks=int((parent or {}).get("ticks", 0)),
                    feedback_replays=int(parent is not None and "F1" in tiers)), attempt_kind)
                if setup is None:
                    async with self.working_session(directory / "setup_logs") as client:
                        setup = await client.start_episode(spec)
                        self.check_setup(spec, setup)
                        await client.close_episode()
                    write_json(out_dir / "initial_public_setup.json", setup)
                feedback = None
                if parent:
                    feedback = build_recovery_feedback(parent, tiers=tiers, agent_profile=access["agent_profile"], remaining_budget={
                        "tokens": token_limit - recovery_tokens, "attempts": maximum - len(attempts),
                        "depth": depth_limit - depth + 1})
                    feedback.update(checkpoint_kind=kind, failure_type=(parent.get("failure") or {}).get("type"),
                        strategy_requirement="Repair the stated restored parent checkpoint; declare recovery_strategy.")
                    if "F1" in tiers and not feedback.get("frame_refs"):
                        replay = await self.verify(spec, parent, directory / "feedback_frames",
                                                   render=True, feedback_only=True)
                        feedback_ticks += int(replay.get("ticks", 0))
                        if not (replay.get("status") == "valid" and replay.get("verdict_match") is True
                                and (replay.get("digest_match") is True or replay.get("state_match") is True)
                                and replay.get("observation_ref")):
                            raise RuntimeError("F1 camera replay failed independent verification")
                        feedback["frame_refs"] = frame_refs(replay["observation_ref"])
                        feedback["tiers"]["F1"].update(frame_refs=feedback["frame_refs"],
                            images_available=True, image_content_included=True)
                candidate = await self.generate({**cell, "sample_idx": len(attempts) if parent else cell.get("sample_idx", 0)},
                    directory, setup=setup, feedback=feedback,
                    token_budget=token_limit - recovery_tokens if parent else None)
                if parent:
                    recovery_tokens += sum(token_cost(candidate)["logical_" + key] for key in TOKEN_KEYS)
                if not candidate["gate"]["ok"]:
                    row = self._rejected(cell, candidate, directory, attempt_id, attempt_kind, privilege)
                    budget.settle(reservation, feedback_ticks)
                else:
                    if parent:
                        failed = next((block for block in reversed(parent.get("blocks", []))
                                       if block.get("status") != "success"), {})
                        execution = await recover_attempt(
                            lambda directory=directory: self.session(directory / "worker_logs"), spec, parent,
                            candidate["program"], directory / "trajectory", attempt_id=attempt_id,
                            checkpoint_kind=kind,
                            checkpoint_tick=failed.get("start_tick", 0) if kind == "pre_failure_block" else None,
                            checkpoint_digest=failed.get("start_state_digest") if kind == "pre_failure_block" else None,
                            checkpoint_values=failed.get("start_state_values") if kind == "pre_failure_block" else None,
                            budgets=self.budgets(), program_privilege=privilege,
                            sustain_checks=spec["sustain_checks"])
                        replay = execution.get("replay", {})
                    else:
                        request = {"attempt_id": attempt_id, "out_dir": str(directory),
                            "program": candidate["program"], "budgets": self.budgets(),
                            "settle_ticks": 125, "sustain_checks": spec["sustain_checks"],
                            **access_fields}
                        async with self.working_session(directory / "worker_logs") as client:
                            actual = await client.start_episode(spec)
                            self.check_setup(spec, actual)
                            try:
                                execution = await client.run_attempt(request)
                            finally:
                                await client.close_episode()
                        write_json(directory / "execution.json", execution)
                        replay = await self.verify(spec, execution, directory / "verification")
                    row = self._record(cell, execution, replay, directory, attempt_kind, privilege)
                    prefix = int((execution.get("checkpoint") or {}).get("tick", 0)) if parent else 0
                    suffix = (int(execution.get("endpoint", {}).get("recovery", {}).get("ticks", 0))
                              if parent else int(execution.get("ticks", 0)))
                    verify_ticks = int(replay.get("ticks", 0))
                    row["cost"] = {**token_cost(candidate), "ticks": suffix,
                        "prefix_replay_ticks": prefix, "verification_ticks": verify_ticks,
                        "feedback_replay_ticks": feedback_ticks,
                        "sim_seconds": (suffix + prefix + verify_ticks + feedback_ticks) / 250,
                        "wall_seconds": time.monotonic() - attempt_started}
                    if not uncertain_physics(execution) and replay.get("status") != "infra_error":
                        budget.settle(reservation, suffix + prefix + verify_ticks + feedback_ticks)
                row.update(depth=depth, **{key: candidate[key] for key in
                    ("model_id", "prompt_hash", "code_hash", "cache_hit") if key in candidate})
                if parent:
                    row["parent_attempt_id"] = parent["attempt_id"]
            except EpisodeBudgetExhausted as exc:
                if reservation:
                    budget.settle(reservation, feedback_ticks)
                errors.append({"kind": "budget_exhausted", "reason": str(exc)})
                break
            except Exception as exc:  # noqa: BLE001 - preserve uncertain provider/worker failures
                row = {**cell, "status": "infra_error", "success": False,
                    "attempt_id": attempt_id, "attempt_kind": attempt_kind,
                    "attempt_dir": str(directory), "depth": depth,
                    "reason": scrub_secrets(f"{type(exc).__name__}: {exc}"),
                    "cost": {**token_cost(candidate), "ticks": 0,
                             "sim_seconds": feedback_ticks / 250}, "replay": {}}
            row.update(access_fields)
            write_json(directory / "attempt.json", row)
            attempts.append(row)
            if row.get("success"):
                break
            # All siblings of a parent precede grandchildren, including when
            # a parent had multiple checkpoint kinds in the frozen original.
            if (row.get("status") == "valid" and (row.get("failure") or {}).get("recoverable")
                    and depth < depth_limit and options.get("recovery", True)):
                queue.extend((row, depth + 1, checkpoint, index)
                             for checkpoint in kinds for index in range(branches))
            if not work:
                work, queue = queue, []
        valid = [attempt for attempt in attempts if attempt.get("status") == "valid"]
        executed = [attempt for attempt in valid if attempt.get("executed") is not False]
        successful = next((attempt for attempt in attempts if attempt.get("success")), None)
        first = attempts[0] if attempts else {}
        selected = successful or (executed[-1] if executed else first)
        outcome = ("episode_recovery_success" if successful and successful["attempt_kind"] == "recovery"
                   else "first_success" if successful else "complete_fail" if valid else None)
        for attempt in attempts:
            attempt["root_outcome"] = outcome
            attempt["outcome"] = ("first_success" if attempt.get("success") and attempt["attempt_kind"] == "initial"
                else "episode_recovery_success" if attempt.get("success") else "correction_still_fail"
                if attempt["attempt_kind"] == "recovery" else "complete_fail")
        result = {**cell, **access_fields, "backend": "robotwin2", "agent_harness": "ASPIRE benchmark port",
            "native_executor": "cap_harness.runtime.ProgramExecutor",
            "provider": self.config["generation"].get("provider"),
            "status": "valid" if valid else first.get("status", "budget_exhausted" if errors else "infra_error"),
            "execution_complete": bool(attempts) and all(attempt.get("status") in {"valid", "invalid_vacuous"}
                                                        for attempt in attempts),
            "executed": bool(executed), "success": bool(successful), "initial_success": bool(first.get("success")),
            "recovered": bool(successful and successful["attempt_kind"] == "recovery"),
            "outcome": outcome, "complete_fail": bool(valid) and not successful,
            "failure": selected.get("failure"), "verdict": selected.get("verdict"),
            "replay": selected.get("replay"), "attempts": attempts, "budget_activity": errors,
            "replay_digest_match": all(attempt["replay"].get("digest_match") is True for attempt in executed) if executed else None,
            "replay_state_match": all(attempt["replay"].get("digest_match") is True or
                attempt["replay"].get("state_match") is True for attempt in executed) if executed else None,
            "replay_verdict_match": all(attempt["replay"].get("verdict_match") is True for attempt in executed) if executed else None,
            "expert_valid": cell.get("expert_valid"), "generator_config_hash": sha256({"ASPIRE": adapter_sources()}),
            "cost": {**{key: sum(attempt.get("cost", {}).get(key, 0) for attempt in attempts) for key in
                       (*COST_TOKEN_KEYS, "ticks", "sim_seconds")}, "wall_seconds": time.monotonic() - started}}
        write_json(out_dir / "outcomes.json", {attempt["attempt_id"]: {
            "outcome": attempt["outcome"], "root_outcome": outcome} for attempt in attempts})
        return result

    def close(self):
        if self._pool:
            self._pool.close()
        if self.provider:
            self.provider.close()


async def _main(args):
    protocol = json.loads(Path(args.protocol).read_text())
    short = protocol["short"]
    config = short["original_execution_configuration"]
    cells = [cell for cell in short["episode_cells"] if cell.get("group") == "B_prime"]
    if args.task:
        cells = [cell for cell in cells if cell["task"] == args.task]
    if args.seed is not None:
        cells = [cell for cell in cells if int(cell["seed"]) == args.seed]
    if args.smoke:
        cells = cells[:1]
    paired_path = Path(args.protocol).parent / "paired_baseline.json"
    if paired_path.exists():
        paired = json.loads(paired_path.read_text())
        expected = {(row["task"], row["seed"]): row.get("initial_setup_digest")
                    for row in paired.get("short_episodes", [])}
        cells = [{**cell, **({"expected_setup_digest": expected[cell["task"], cell["seed"]]}
                            if expected.get((cell["task"], cell["seed"])) else {})} for cell in cells]
    output = validate_output(args.output, test=args.test)
    executor = AspireRobotwinExecutor(config, output=output)
    try:
        for cell in cells:
            directory = output / cell["task"] / f"seed_{cell['seed']}"
            if (directory / "execution_result.json").exists():
                raise FileExistsError(f"existing episode result: {directory}")
            result = await executor.execute_cell(cell, directory)
            print(json.dumps({"task": cell["task"], "seed": cell["seed"],
                              "status": result["status"], "success": result["success"]}), flush=True)
    finally:
        executor.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    asyncio.run(_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
