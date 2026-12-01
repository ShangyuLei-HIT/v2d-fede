"""Provider-driven native execution with independent action replay for every verdict."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fede_runtime.ids import sha256
from fede_runtime.native_gate import check_native_program as check_program
from fede_runtime.permissions import campaign_information_access, information_access

from .cap_generation.generator import CandidateGenerator
from .episode_budget import (
    ACTIVE_BUDGET,
    MATCHED_GROUPS,
    EpisodeBudget,
    EpisodeBudgetExhausted,
    budgeted_provider,
    simulation_reserve,
    uncertain_physics,
)
from .generation.task_prompt import public_instruction, task_prompt
from .providers.base import scrub_secrets
from .providers.factory import provider_from_config
from .usage import COST_TOKEN_KEYS, TOKEN_KEYS, token_cost


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scrub_secrets(value), indent=2, ensure_ascii=False,
                               default=str) + "\n")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


class NativeExecutor:
    """All simulator access goes through workers; callers supply frozen cell specs.

    Injecting a session factory and provider permits protocol tests without a GPU.
    The default path never substitutes a fake world or fake provider after a failure.
    """

    def __init__(self, config, *, output=None, provider=None, session_factory=None):
        self.config = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        self.backend = self.config.get("backend", {})
        self.output = Path(output or self.config.get("storage", {}).get("root", "runs/fede"))
        self.provider = provider
        self._session_factory = session_factory
        self._provider_lock = asyncio.Lock()
        self._pool = None
        self._visual = None
        self._recorded_bytes = None

    def check_storage(self):
        from .storage import unique_file_bytes

        storage = self.config.get("storage", {})
        quota = float(storage.get("disk_quota_gb", 0)) * (1024 ** 3)
        # Media is written after execute_cell and finalization adds CAS hard
        # links. Count current unique files at every admission boundary.
        self._recorded_bytes = unique_file_bytes(self.output)
        if quota and self._recorded_bytes >= quota:
            raise RuntimeError("campaign disk quota exhausted; existing evidence was preserved")
        existing = self.output.resolve()
        while not existing.exists():
            existing = existing.parent
        if shutil.disk_usage(existing).free < int(storage.get("min_free_bytes", 64 * 1024 ** 2)):
            raise RuntimeError("insufficient free disk space for a native attempt")

    @asynccontextmanager
    async def working_session(self, output):
        if self._session_factory:
            async with self.session(output) as client:
                yield client
            return
        from .worker_pool import WorkerPool

        if self._pool is None:
            self._pool = WorkerPool(self.backend, self.output / "workers")
        async with self._pool.lease() as client:
            yield client

    @asynccontextmanager
    async def session(self, output):
        if self._session_factory:
            async with self._session_factory() as client:
                yield client
            return
        from .eal.backends.robotwin import RoboTwinWorkerClient
        from .workers import WorkerProcess, WorkerSpec

        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        # Linux Unix sockets have a 108-byte path limit. Only IPC addresses use
        # /tmp; every log, scene and diagnostic artifact belongs to the run.
        with tempfile.TemporaryDirectory(prefix="fede-ipc-") as ipc:
            socket = Path(ipc) / "worker.sock"
            slots = self.backend.get("gpu_slots") or [{"gpu": 0}]
            slot = slots[0]
            gpu = slot.get("gpu", 0) if isinstance(slot, dict) else slot
            worker = WorkerProcess(WorkerSpec(root=self.backend["root"],
                python=self.backend["python"], gpu=gpu, socket=str(socket),
                log_dir=str(output))).start()
            client = None
            try:
                deadline = time.monotonic() + self.backend.get("worker_timeout_s", 180)
                while not socket.exists():
                    if not worker.alive():
                        raise RuntimeError(f"worker exited; inspect {output}")
                    if time.monotonic() > deadline:
                        raise TimeoutError("worker startup timeout")
                    await asyncio.sleep(0.1)
                client = await RoboTwinWorkerClient.connect(socket,
                    start_timeout_s=self.backend.get("episode_start_timeout_s", 360))
                yield client
            finally:
                if client:
                    try:
                        await client.close()
                    except (OSError, EOFError):
                        pass
                worker.stop()

    def episode_spec(self, cell):
        return {"task": cell["task"], "seed": int(cell["seed"]),
            "embodiment": [cell.get("embodiment", "aloha-agilex")],
            "task_config": self.backend.get("task_config", "demo_clean"),
            "load_simulator": True,
            "sustain_checks": self.config.get("grader", {}).get("sustain_checks", 50),
            **({"workspace": self.backend["workspace"]} if self.backend.get("workspace") else {}),
            **self.information_access(cell)}

    def information_access(self, cell):
        access = campaign_information_access(self.config, cell.get("options", {}))
        return {key: access[key] for key in ("agent_profile", "program_privilege", "prompt_privilege")} | {"information_access": access}

    def budgets(self):
        execution = self.config.get("execution", {})
        return {"max_ticks": execution.get("max_ticks_per_attempt", 15000),
                "max_plan_calls": execution.get("max_plan_calls", 200),
                "block_timeout_s": execution.get("block_timeout_s", 120),
                "attempt_timeout_s": execution.get("attempt_timeout_s", 600)}

    async def generate(self, cell, output, *, setup=None, feedback=None, token_budget=None):
        output = Path(output)
        options = cell.get("options", {})
        generator = dict(cell.get("generator_config", options.get("generator_spec", {})))
        generator.update(self.information_access(cell))
        if options.get("exemplar_source") == "none":
            generator.pop("exemplars", None)
        generation = {**self.config.get("generation", {}), **generator.get("sampler_params", {})}
        if generator.get("model"):
            generation["model"] = generator["model"]
        if setup is None:
            async with self.working_session(output / "setup_logs") as client:
                setup = await client.start_episode(self.episode_spec(cell))
                await client.close_episode()
        instruction = public_instruction(self.backend["root"], cell["task"])
        prompt, attrs = task_prompt(instruction, setup,
            mode=options.get("prompt_mode", generation.get("prompt_mode", "instruction")),
            generator=generator, feedback=feedback)
        from .generation.observations import image_blocks

        images = image_blocks((feedback or {}).get("frame_refs", []), generation.get("provider"))
        max_output_tokens = generation.get("max_output_tokens", 4096)
        max_repairs = generation.get("max_gate_repairs", 2)
        if token_budget is not None:
            # UTF-8 byte count conservatively bounds prompt tokens. Recovery
            # gate repair is a separate later branch when its reserve is small.
            max_repairs = 0
            max_output_tokens = min(max_output_tokens, int(token_budget) - len(prompt.encode("utf-8")))
            if max_output_tokens < 1:
                if ACTIVE_BUDGET.get() is not None:
                    ACTIVE_BUDGET.get().note_stop("recovery_tokens", "recovery generation",
                        requested=len(prompt.encode("utf-8")) + 1, remaining=max(0, int(token_budget)))
                raise EpisodeBudgetExhausted("recovery token budget exhausted before provider call")
        output.mkdir(parents=True, exist_ok=True)
        (output / "prompt.txt").write_text(prompt)
        async with self._provider_lock:
            if self.provider is None:
                self.provider = provider_from_config(self.config, output=self.output)
            candidate = await asyncio.to_thread(
                CandidateGenerator(budgeted_provider(self.provider),
                    max_gate_repairs=max_repairs).generate,
                prompt, prompt_hash=sha256(prompt), model=generation.get("model", ""),
                sample_idx=int(cell.get("sample_idx", 0)),
                temperature=generation.get("temperature", generation.get("temperatures", [0.2])[
                    int(cell.get("sample_idx", 0)) % len(generation.get("temperatures", [0.2]))]),
                max_output_tokens=max_output_tokens, self_attrs=attrs,
                top_p=generation.get("top_p"), image_blocks=images,
                require_recovery=bool((feedback or {}).get("strategy_requirement")
                                      or (feedback or {}).get("requirement")))
        source = scrub_secrets(candidate.source)
        (output / "program.py").write_text(source)
        result = {**candidate.as_dict(), "program": source,
                  "usage": dict(candidate.usage or candidate.response.usage), "instruction": instruction,
                  "cache_hit": candidate.response.cache_hit,
                  "provider": generation.get("provider", "fake"),
                  **self.information_access(cell),
                  "prompt_privileged_access": setup.get("prompt_privileged_access", []),
                  "generation_input_manifest": {name: {"available": name in setup,
                      "sha256": sha256(setup[name]) if name in setup else None}
                      for name in ("world_fact", "robot_observable", "scene_metadata", "task_context")}}
        write_json(output / "candidate.json", result)
        return result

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
            failure_tick = (execution.get("failure") or {}).get("first_detected_tick", last)
            failed = next((b for b in reversed(execution.get("blocks") or [])
                           if b.get("status") != "success"), {})
            block_tick = failed.get("start_tick", failed.get("tick0", failure_tick))
            request.update(observation_output=str(output / "observations.npz"),
                           observation_ticks=sorted({max(1, min(last, int(failure_tick or last))),
                                                     max(1, min(last, int(block_tick or 1))), last}),
                           frame_every_ticks=last + 1)
        elif render:
            if self.config.get("storage", {}).get("visual_augmentation"):
                request["visual_augmentation"] = self.config["storage"]["visual_augmentation"]
            request.update(video_output=str(output / "replay.mp4"), video_stride=15,
                           video_fps=15, output=str(output / "final.png"),
                           observation_output=str(output / "observations.npz"),
                           frame_every_ticks=self.config.get("execution", {}).get("frame_every_ticks", 15))
        async with self.session(output / "worker_logs") as client:
            await client.start_episode({**spec, "replay_only": True})
            replay = await (client.render(request) if render else client.replay(request))
            await client.close_episode()
        replay["verdict_match"] = all(replay.get("verdict", {}).get(key) ==
            execution.get("verdict", {}).get(key) for key in ("hb_strict", "rt_native"))
        replay["fresh_worker"] = True
        write_json(output / "replay.json", replay)
        return replay

    async def execute_cell(self, cell, out_dir):
        budget = EpisodeBudget(self.config) if cell.get("group") in MATCHED_GROUPS else None
        token = ACTIVE_BUDGET.set(budget)
        try:
            try:
                result = await self._execute_cell(cell, out_dir)
            except EpisodeBudgetExhausted as exc:
                result = {**cell, "backend": "robotwin2", "status": "budget_exhausted",
                          "execution_complete": True, "executed": False, "success": False,
                          "outcome": "complete_fail", "attempts": [], "reason": str(exc),
                          "provider": self.config.get("generation", {}).get("provider"),
                          "generator_config_hash": sha256(cell.get("generator_config",
                              cell.get("options", {}).get("generator_spec", {}))),
                          "cost": dict.fromkeys((*COST_TOKEN_KEYS, "sim_seconds", "ticks"), 0)}
            if budget is not None:
                result["episode_budget"] = budget.report()
                write_json(Path(out_dir) / "execution_result.json", result)
            return result
        finally:
            ACTIVE_BUDGET.reset(token)
            if budget is not None:
                write_json(Path(out_dir) / "episode_budget.json", budget.report())

    async def _execute_cell(self, cell, out_dir):
        self.check_storage()
        if self.backend.get("name") not in {"robotwin2", "robotwin"}:
            raise ValueError("NativeExecutor requires backend.name=robotwin2")
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cell = dict(cell)
        options = cell.get("options", {})
        group = cell.get("group", "A")
        if (group != "E0" and cell.get("split") not in {None, "diagnostic"}
                and self.config.get("generation", {}).get("provider", "fake") == "fake"):
            raise ValueError("formal generated groups require a real provider; use diagnostic split for fake tests")
        mode = options.get("generation_mode", self.config.get("generation", {}).get("mode", "oneshot"))
        if mode == "blockwise" and group not in {"A", "E0"}:
            raise ValueError("blockwise supports group A only; matched-budget groups require oneshot/fresh_repair")
        if mode == "blockwise" and group != "E0":
            from .generation.blockwise import run_blockwise
            return await run_blockwise(self, cell, out_dir)
        if mode not in {"oneshot", "fresh_repair"}:
            raise ValueError(f"generation mode requires an explicit implementation: {mode}")
        spec = self.episode_spec(cell)
        write_json(out_dir / "episode.json", spec)
        attempts = []
        episode_budget = ACTIVE_BUDGET.get()
        budget_activity = []
        started = time.monotonic()
        tokens = dict.fromkeys(COST_TOKEN_KEYS, 0)
        generator = cell.get("generator_config", options.get("generator_spec", {}))
        initial_n = int(generator.get("sampler_params", {}).get("n", 1))
        reset_limit = int(options.get("reset_limit", 1)) if group == "A_k" else initial_n
        max_attempts = int(options.get("max_attempts", 7 if group in {"B", "B_prime", "D"} else 1))
        if reset_limit < 1 or max_attempts < 1:
            raise ValueError("attempt budgets must be positive")
        if initial_n > max_attempts:
            raise ValueError("sampler n exceeds the frozen attempt budget")
        if options.get("rsi") and not generator:
            return {"backend": "robotwin2", "status": "unavailable",
                    "reason": "RSI group requires an evaluated generator_spec"}
        program_privilege = spec["program_privilege"]
        for index in range(min(reset_limit, max_attempts)):
            attempt_started = time.monotonic()
            attempt_dir = out_dir / f"attempt-{index:03d}"
            try:
                sim_reservation = episode_budget.reserve("sim_ticks", simulation_reserve(
                    self.budgets(), sustain_checks=spec["sustain_checks"]), "initial attempt") if episode_budget else None
            except EpisodeBudgetExhausted:
                if not attempts:
                    raise
                break
            candidate = options.get("candidate")
            source = options.get("program_source") or (candidate or {}).get("program")
            if group != "E0" and source is None:
                feedback = None
                if mode == "fresh_repair" and attempts:
                    from .generation.feedback import build_recovery_feedback
                    feedback = build_recovery_feedback(attempts[-1], tiers=("F0", "F2"),
                        agent_profile=spec["agent_profile"])
                    feedback["state"] = "fresh reset of the same episode seed"
                try:
                    candidate = await self.generate({**cell,
                        "sample_idx": int(cell.get("sample_idx", 0)) + index}, attempt_dir,
                        feedback=feedback)
                except EpisodeBudgetExhausted:
                    if sim_reservation:
                        episode_budget.settle(sim_reservation, 0)
                    if not attempts:
                        raise
                    break
                source = candidate["program"]
            elif candidate and episode_budget:
                cost = token_cost(candidate)
                try:
                    episode_budget.charge_tokens({key: cost["logical_" + key] for key in TOKEN_KEYS},
                                                 "supplied candidate")
                except EpisodeBudgetExhausted:
                    episode_budget.settle(sim_reservation, 0)
                    if not attempts:
                        raise
                    break
            if candidate:
                candidate_cost = token_cost(candidate)
                for key in tokens:
                    tokens[key] += candidate_cost[key]
            attempt_dir.mkdir(parents=True, exist_ok=True)
            if source is not None:
                (attempt_dir / "program.py").write_text(source)
                gate = check_program(source)
                if not gate.ok or (candidate and candidate.get("gate", {}).get("ok") is False):
                    row = self._rejected_candidate(cell, candidate or {},
                        (candidate or {}).get("gate") or gate.to_dict(), attempt_dir,
                        f"{cell.get('cell_id', 'cell')}-{index}", "initial", program_privilege)
                    row.update(self.information_access(cell))
                    write_json(attempt_dir / "attempt.json", row)
                    attempts.append(row)
                    if sim_reservation:
                        episode_budget.settle(sim_reservation, 0)
                    continue
            request = {"attempt_id": f"{cell.get('cell_id', 'cell')}-{index}",
                       "out_dir": str(attempt_dir), "program": source,
                       "budgets": self.budgets(), "settle_ticks": 125,
                       "sustain_checks": spec["sustain_checks"],
                       "program_privilege": program_privilege}
            if options.get("injection"):
                request["injection"] = options["injection"]
            try:
                async with self.working_session(attempt_dir / "worker_logs") as client:
                    await client.start_episode(spec)
                    execution = await (client.run_expert(request) if group == "E0"
                                       else client.run_attempt(request))
                    await client.close_episode()
            except Exception as exc:  # noqa: BLE001 - persist the failed boundary without losing earlier attempts
                execution = {"status": "infra_error", "attempt_id": request["attempt_id"],
                             "reason": f"{type(exc).__name__}: {exc}"}
            write_json(attempt_dir / "execution.json", execution)
            try:
                replay = await self.verify(spec, execution, attempt_dir / "verification")
            except Exception as exc:  # noqa: BLE001 - independent replay failure must retain Pass A evidence
                replay = {"status": "infra_error", "reason": f"{type(exc).__name__}: {exc}"}
                write_json(attempt_dir / "verification/replay.json", replay)
            row = self._attempt_record(cell, execution, replay, attempt_dir, "initial",
                                       program_privilege)
            row.update(self.information_access(cell))
            row.update({key: candidate[key] for key in ("model_id", "prompt_hash", "code_hash", "cache_hit",
                        "prompt_privileged_access", "generation_input_manifest")
                        if candidate and key in candidate})
            row["cost"] = {**token_cost(candidate or {}),
                           "ticks": int(execution.get("ticks", 0)),
                           "verification_ticks": int(replay.get("ticks", 0)),
                           "sim_seconds": (execution.get("ticks", 0) + replay.get("ticks", 0)) / 250,
                           "wall_seconds": time.monotonic() - attempt_started}
            if sim_reservation and execution.get("status") != "infra_error" and replay.get("status") != "infra_error":
                episode_budget.settle(sim_reservation, int(execution.get("ticks", 0)) + int(replay.get("ticks", 0)))
            write_json(attempt_dir / "attempt.json", row)
            attempts.append(row)
            if row.get("success"):
                break

        recovery_enabled = options.get("recovery", group in {"B", "B_prime", "D"})
        if recovery_enabled and attempts and not any(row.get("success") for row in attempts):
            from .recovery.native import recover_attempt

            queue = [(attempts[0], 0)]
            recovery = self.config.get("recovery", {})
            recovery_tokens = 0
            token_budget = int(recovery.get("recovery_token_budget", 60000))
            while queue and len(attempts) < max_attempts:
                parent, depth = queue.pop(0)
                failure = parent.get("failure") or {}
                if (parent.get("status") != "valid" or not failure.get("recoverable")
                        or depth >= int(recovery.get("max_depth", 2))):
                    continue
                kinds = generator.get("checkpoint_preference") or options.get(
                    "checkpoint_kinds", ["failure_settled"])
                if isinstance(kinds, str):
                    kinds = [kinds]
                n_recovery = int(generator.get("recovery_candidates",
                    options.get("n_recovery", recovery.get("n_recovery", 3))))
                for kind in kinds:
                    for branch in range(n_recovery):
                        if episode_budget and episode_budget.stops:
                            queue.clear()
                            break
                        if len(attempts) >= max_attempts:
                            break
                        if recovery_tokens >= token_budget:
                            if episode_budget:
                                episode_budget.note_stop("recovery_tokens", "recovery generation",
                                                         requested=1, remaining=0)
                            queue.clear()
                            break
                        index = len(attempts)
                        attempt_started = time.monotonic()
                        attempt_dir = out_dir / f"attempt-{index:03d}"
                        from .generation.feedback import build_recovery_feedback

                        tiers = options.get("feedback", recovery.get("feedback", ["F0", "F1", "F2"]))
                        try:
                            sim_reservation = episode_budget.reserve("sim_ticks", simulation_reserve(
                                self.budgets(), sustain_checks=spec["sustain_checks"],
                                parent_ticks=int(parent.get("ticks", 0)),
                                feedback_replays=int("F1" in tiers) + int("F3" in tiers)),
                                "recovery branch") if episode_budget else None
                        except EpisodeBudgetExhausted:
                            queue.clear()
                            break
                        feedback = build_recovery_feedback(parent, tiers=tiers,
                            agent_profile=spec["agent_profile"], remaining_budget={
                            "tokens": token_budget - recovery_tokens,
                            "attempts": max_attempts - len(attempts),
                            "depth": int(recovery.get("max_depth", 2)) - depth})
                        feedback.update(failure_type=failure.get("type"), checkpoint_kind=kind,
                            strategy_requirement="Declare recovery_strategy in PROGRAM; repair the current state.")
                        candidate = {}
                        feedback_token_cost = dict.fromkeys(COST_TOKEN_KEYS, 0)
                        feedback_replay_ticks = 0
                        try:
                            if "F1" in tiers and not feedback.get("frame_refs"):
                                from .generation.observations import frame_refs
                                render = await self.verify(spec, parent, attempt_dir / "feedback_frames",
                                                           render=True, feedback_only=True)
                                feedback_replay_ticks += int(render.get("ticks", 0))
                                if not (render.get("status") == "valid" and
                                        (render.get("digest_match") is True or render.get("state_match") is True)
                                        and render.get("verdict_match") is True and render.get("observation_ref")):
                                    raise RuntimeError("F1 requires independently verified camera frames")
                                feedback["frame_refs"] = frame_refs(render["observation_ref"])
                                feedback["tiers"]["F1"].update(frame_refs=feedback["frame_refs"],
                                    images_available=True, image_content_included=True)
                            if "F3" in tiers:
                                from .generation.visual_feedback import VisualFeedback
                                if self._visual is None:
                                    self._visual = VisualFeedback(self, output=self.output)
                                visual = await self._visual({"instruction": public_instruction(
                                    self.backend["root"], cell["task"])}, [parent], attempt_dir / "visual")
                                feedback_replay_ticks += int(visual.get("render_ticks", 0))
                                visual_cost = token_cost(visual)
                                for key in tokens:
                                    value = visual_cost[key]
                                    tokens[key] += value
                                    feedback_token_cost[key] += value
                                    if key in {"logical_input_tokens", "logical_output_tokens"}:
                                        recovery_tokens += value
                                if visual.get("status") != "valid":
                                    raise RuntimeError("F3 visual feedback unavailable: " + visual.get("reason", "unknown"))
                                feedback["visual_observations"] = visual["observations"]
                            candidate = await self.generate({**cell, "sample_idx": index},
                                attempt_dir, feedback=feedback, token_budget=token_budget - recovery_tokens)
                            recovery_tokens += sum(token_cost(candidate)["logical_" + key] for key in TOKEN_KEYS)
                            for key in tokens:
                                tokens[key] += token_cost(candidate)[key]
                            if not candidate["gate"].get("ok"):
                                child = self._rejected_candidate(cell, candidate,
                                    candidate["gate"], attempt_dir,
                                    f"{cell.get('cell_id', 'cell')}-{index}", "recovery", program_privilege)
                            else:
                                tick = None
                                checkpoint_digest = None
                                checkpoint_values = None
                                if kind == "pre_failure_block":
                                    blocks = parent.get("blocks") or []
                                    block = next((b for b in reversed(blocks)
                                                  if b.get("status") != "success"), {})
                                    tick = block.get("start_tick", block.get("tick0", 0))
                                    checkpoint_digest = block.get("start_state_digest")
                                    checkpoint_values = block.get("start_state_values")
                                child = await recover_attempt(
                                    lambda directory=attempt_dir: self.session(directory / "worker_logs"), spec,
                                    parent, candidate["program"], attempt_dir / "trajectory",
                                    attempt_id=f"{cell.get('cell_id', 'cell')}-{index}",
                                    checkpoint_kind=kind, checkpoint_tick=tick,
                                    checkpoint_digest=checkpoint_digest, checkpoint_values=checkpoint_values,
                                    budgets=self.budgets(), program_privilege=program_privilege,
                                    sustain_checks=spec["sustain_checks"])
                        except EpisodeBudgetExhausted as exc:
                            feedback_replay_ticks += int(getattr(exc, "render_ticks", 0))
                            if sim_reservation:
                                episode_budget.settle(sim_reservation, feedback_replay_ticks)
                            budget_activity.append({"kind": "feedback_before_budget_stop",
                                                    "ticks": feedback_replay_ticks})
                            queue.clear()
                            break
                        except Exception as exc:  # noqa: BLE001 - preserve the failed child and immutable parent
                            child = {"status": "infra_error", "reason": f"{type(exc).__name__}: {exc}"}
                        child.setdefault("attempt_id", f"{cell.get('cell_id', 'cell')}-{index}")
                        row = self._attempt_record(cell, child, child.get("replay", {}),
                            attempt_dir, "recovery", program_privilege)
                        row.update(parent_attempt_id=parent.get("attempt_id"), depth=depth + 1)
                        row.update({key: candidate[key] for key in ("model_id", "prompt_hash", "code_hash", "cache_hit")
                                    if key in candidate})
                        suffix_ticks = child.get("endpoint", {}).get("recovery", {}).get("ticks", 0)
                        prefix_ticks = (child.get("checkpoint") or {}).get("tick", 0)
                        verify_ticks = child.get("replay", {}).get("ticks", 0)
                        child_token_cost = token_cost(candidate)
                        for key in COST_TOKEN_KEYS:
                            child_token_cost[key] += feedback_token_cost[key]
                        row.update(self.information_access(cell))
                        row.update({key: candidate[key] for key in
                            ("prompt_privileged_access", "generation_input_manifest") if key in candidate})
                        row["cost"] = {**child_token_cost, "ticks": suffix_ticks,
                            "prefix_replay_ticks": prefix_ticks, "verification_ticks": verify_ticks,
                            "feedback_replay_ticks": feedback_replay_ticks,
                            "sim_seconds": (suffix_ticks + prefix_ticks + verify_ticks + feedback_replay_ticks) / 250,
                            "wall_seconds": time.monotonic() - attempt_started}
                        if sim_reservation and not uncertain_physics(child):
                            episode_budget.settle(sim_reservation,
                                int(suffix_ticks + prefix_ticks + verify_ticks + feedback_replay_ticks))
                        write_json(attempt_dir / "attempt.json", row)
                        attempts.append(row)
                        if row.get("success"):
                            break
                        queue.append((row, depth + 1))
                    if any(row.get("success") for row in attempts):
                        break
                if any(row.get("success") for row in attempts):
                    break

        successful = next((row for row in attempts if row.get("success")), None)
        valid = [row for row in attempts if row.get("status") == "valid"]
        executed = [row for row in valid if row.get("executed") is not False]
        root = attempts[0] if attempts else {}
        outcome = (None if not valid else "episode_recovery_success" if successful and
                   successful.get("attempt_kind") == "recovery" else
                   "first_success" if successful else "complete_fail")
        for row in attempts:
            row.update(self.information_access(cell))
            row["outcome"] = (None if row.get("status") != "valid" else "episode_recovery_success" if row.get("success") and
                row.get("attempt_kind") == "recovery" else "first_success" if row.get("success")
                else "correction_still_fail" if row.get("attempt_kind") == "recovery" else "complete_fail")
            row["root_outcome"] = outcome
        write_json(out_dir / "outcomes.json", {str(row.get("attempt_id")): {
            "outcome": row["outcome"], "root_outcome": outcome} for row in attempts})
        result = {**{key: cell[key] for key in ("task", "seed", "embodiment", "split",
                   "item_id", "sample_idx", "group") if key in cell},
            "backend": "robotwin2", "provider": self.config.get("generation", {}).get("provider"),
            **self.information_access(cell),
            "generator_config_hash": sha256(generator),
            "status": "valid" if valid else root.get("status", "infra_error"),
            "executed": any(row.get("executed") is not False for row in attempts),
            "failure": (successful or root).get("failure"),
            "replay": {"status": "not_applicable"} if not executed else (successful or root).get("replay"),
            "execution_complete": bool(attempts) and all(row.get("status") in
                ({"valid", "invalid_vacuous", "invalid_expert", "invalid_setup"} if group == "E0"
                 else {"valid", "invalid_vacuous"}) for row in attempts),
            "success": bool(successful), "initial_success": bool(root.get("success")),
            "recovered": bool(successful and successful.get("attempt_kind") == "recovery"),
            "outcome": outcome, "complete_fail": bool(valid) and not bool(successful),
            "verdict": (successful or root).get("verdict"), "attempts": attempts,
            "replay_digest_match": all(row["replay"].get("digest_match") is True for row in executed) if executed else None,
            "replay_state_match": all(row["replay"].get("digest_match") is True or row["replay"].get("state_match") is True for row in executed) if executed else None,
            "replay_verdict_match": all(row["replay"].get("verdict_match") is True for row in executed) if executed else None,
            "cost": {**tokens, "ticks": sum(row.get("cost", {}).get("ticks", 0) for row in attempts),
                     "sim_seconds": sum(row.get("cost", {}).get("sim_seconds", 0) for row in attempts)
                                    + sum(row["ticks"] for row in budget_activity) / 250,
                     "wall_seconds": time.monotonic() - started},
            "budget_activity": budget_activity,
            "expert_valid": bool(successful) if group == "E0" else cell.get("expert_valid")}
        write_json(out_dir / "execution_result.json", result)
        return result

    @staticmethod
    def _rejected_candidate(cell, candidate, gate, output, attempt_id, kind, privilege):
        access = information_access(agent_profile=cell.get("options", {}).get("agent_profile"),
            program_privilege=privilege, prompt_privilege=cell.get("options", {}).get("prompt_privilege"))
        return {**{key: cell[key] for key in ("task", "seed", "embodiment", "split",
                    "item_id", "sample_idx", "group") if key in cell},
                **{key: candidate[key] for key in ("model_id", "prompt_hash", "code_hash", "cache_hit")
                   if key in candidate},
                "schema": "fede.trajectory.attempt.v1", "status": "valid", "execution_status": "valid", "executed": False,
                "attempt_id": attempt_id, "attempt_kind": kind, "attempt_dir": str(output),
                **{key: access[key] for key in ("agent_profile", "program_privilege", "prompt_privilege")},
                "information_access": access, "success": False, "ticks": 0, "gate": gate,
                "failure": {"type": "code_contract", "recoverable": False},
                "verdict": {"hb_strict": "fail", "rt_native": "fail", "provisional": False},
                "verdict_source": "static_gate_rejection", "replay": {"status": "not_applicable"},
                "cost": {**token_cost(candidate), "ticks": 0, "sim_seconds": 0}}

    @staticmethod
    def _attempt_record(cell, execution, replay, output, kind, privilege):
        access = information_access(agent_profile=cell.get("options", {}).get("agent_profile"),
            program_privilege=privilege, prompt_privilege=cell.get("options", {}).get("prompt_privilege"))
        replay_ok = (replay.get("status") == "valid" and (replay.get("digest_match") is True or replay.get("state_match") is True)
                     and replay.get("verdict_match") is True)
        status = execution.get("status", "infra_error")
        unexecuted_contract_failure = (execution.get("executed") is False
            and execution.get("failure", {}).get("type") == "code_contract"
            and execution.get("verdict", {}).get("hb_strict") == "fail")
        if status == "valid" and not replay_ok and not unexecuted_contract_failure:
            status = "infra_error"
        return {**execution, "schema": "fede.trajectory.attempt.v1", "status": status,
            **{key: cell[key] for key in ("split", "embodiment", "sample_idx", "family",
                "group", "item_id", "baseline_variant", "eligible_for_rsi_training") if key in cell},
            "execution_status": execution.get("status"), "attempt_kind": kind,
            "attempt_dir": str(output), "task": cell["task"], "seed": cell["seed"],
            "episode_spec": {key: cell[key] for key in ("task", "seed", "embodiment") if key in cell},
            "success": replay_ok and replay.get("verdict", {}).get("hb_strict") == "success",
            "verdict": replay.get("verdict", execution.get("verdict")),
            "verdict_source": "fresh_action_replay" if replay_ok else "static_gate_rejection" if unexecuted_contract_failure else "unverified",
            **{key: execution.get(key, access[key]) for key in
                ("agent_profile", "program_privilege", "prompt_privilege")},
            "information_access": execution.get("information_access", access),
            "replay": replay}

    def close(self):
        if self._visual:
            self._visual.close()
        if self._pool:
            self._pool.close()
        if self.provider:
            self.provider.close()
