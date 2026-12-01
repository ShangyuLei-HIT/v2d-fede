#!/usr/bin/env python3
"""ASPIRE ProgramExecutor port to the frozen continuous G1 logistics benchmark.

The benchmark's native worker, physical skills, scanner goal, budgets, evaluator,
and media remain the baseline implementation. Only the policy program interface
and its allowlisted execution are supplied by ASPIRE. No formal jobs start on
import, and every episode runs in a separate SDK process.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.abc
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
import types
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "assets/real2sim/logistics_sorting_benchmark"
BASELINE = ROOT / "runs/fede/logistics_clear_all_slots_4x1_20261022"
ASPIRE = ROOT / "renference/code/ASPIRE"
SDK_PYTHON = Path("/workspace/isaacsim-6.1-venv/bin/python")
WORKFLOW_EXCERPTS = {
    ".claude/skills/iterative-debugging/behavior/SKILL.md": (
        "Blocks are written against observed state, never predicted state",
        "Read what actually happened: where the base ended up, what was localized, what the hand holds.",
        "Write the next block against that observed state",
    ),
    ".claude/skills/iterative-debugging/behavior/subagent-prompt.md": (
        "Blocks must re-observe.",
        "A branch your episodes have not entered is untested code, however carefully written.",
        "Preserve every attempt, including failures. Never reuse an attempt directory that exists.",
        "After revising a block, re-read the guards of every block below it.",
    ),
}


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def plain(value):
    """Convert ASPIRE immutable trace mappings without dataclasses.deepcopy."""
    if is_dataclass(value):
        return {field.name: plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "value"):
        return plain(value.value)
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workflow_instructions():
    """Use upstream process instructions without importing its task/seed findings."""
    parts, sources = [], {}
    for relative, excerpts in WORKFLOW_EXCERPTS.items():
        source = ASPIRE / relative
        contents = source.read_text()
        sources[relative] = digest(source)
        for excerpt in excerpts:
            if excerpt not in contents:
                raise ValueError(f"Upstream ASPIRE workflow excerpt changed: {relative}")
        parts.append(relative + ":\n" + "\n".join("> " + excerpt for excerpt in excerpts))
    text = ("Relevant upstream ASPIRE iterative-debugging workflow excerpts:\n\n" +
            "\n\n".join(parts) + "\n\nMatched-benchmark scope overrides: This is a bounded "
            "ASPIRE port over the original G1 APIs, with one live continuous episode and its "
            "original shared budget. Grow executable continuation blocks from observed sensor "
            "and tool feedback; preserve every verified pickup/scan/removal and the current "
            "physical state. Never replay completed physical blocks or reset between parcels. "
            "There are no extra training seeds, repeat evaluations, imported task findings, or "
            "cross-episode skill-library updates. Keep reusable helper functions self-contained "
            "and derive task-specific arguments from current public observations. The registered "
            "G1 tool API below is authoritative for action names, signatures, frames and units. "
            "Assess the affected physical relation from returned evidence before advancing; "
            "a successful API invocation alone does not prove task completion.")
    return text, sources


class FrozenRuntime(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import original baseline source bytes while retaining resource file paths."""

    def __init__(self, baseline_root=BASELINE):
        self.root = Path(baseline_root)
        self.manifest = read(self.root / "runtime_source_snapshot.json")
        if not isinstance(self.manifest, dict) or not self.manifest.get("files"):
            raise ValueError("Original logistics runtime source snapshot is required")
        self.modules = {}
        self.drift = []
        for original, record in self.manifest["files"].items():
            frozen = self.root / record["snapshot"]
            if digest(frozen) != record["sha256"]:
                raise ValueError(f"Baseline source snapshot hash mismatch: {original}")
            if not Path(original).is_file() or digest(original) != record["sha256"]:
                self.drift.append(original)
            for package in ("homebody", "logistics_benchmark"):
                marker = f"/src/{package}/"
                if marker not in original or not original.endswith(".py"):
                    continue
                suffix = original.split(marker, 1)[1]
                package_init = suffix == "__init__.py" or suffix.endswith("/__init__.py")
                pieces = suffix[:-3].split("/")
                if pieces[-1] == "__init__":
                    pieces.pop()
                fullname = ".".join((package, *pieces))
                self.modules[fullname] = (original, frozen, package_init)

    def install(self):
        loaded = [name for name in sys.modules if name in self.modules]
        if loaded:
            raise RuntimeError("Frozen baseline must be installed before runtime imports: " +
                               ", ".join(loaded[:5]))
        sys.meta_path.insert(0, self)
        return self

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            return None
        original, _, package = self.modules[fullname]
        spec = importlib.util.spec_from_loader(fullname, self, origin=original,
                                               is_package=package)
        spec.has_location = True
        if package:
            spec.submodule_search_locations = [str(Path(original).parent)]
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        original, frozen, package = self.modules[module.__name__]
        module.__file__ = original
        if package:
            module.__path__ = [str(Path(original).parent)]
        exec(compile(frozen.read_bytes(), original, "exec", dont_inherit=True), module.__dict__)

    def driver(self):
        original = next(name for name in self.manifest["files"]
                        if name.endswith("/tools/fede/run_logistics_long_horizon.py"))
        record = self.manifest["files"][original]
        frozen = self.root / record["snapshot"]
        module = types.ModuleType("_aspire_frozen_logistics_driver")
        module.__file__ = original
        sys.modules[module.__name__] = module
        exec(compile(frozen.read_bytes(), original, "exec", dont_inherit=True), module.__dict__)
        return module

    def receipt(self):
        return {"schema": "fede.aspire.frozen_runtime.v1",
                "baseline": str(self.root), "source_count": len(self.manifest["files"]),
                "manifest_sha256": digest(self.root / "runtime_source_snapshot.json"),
                "snapshot_bytes_verified": True, "imported_snapshot_modules": sorted(
                    name for name in sys.modules if name in self.modules),
                "live_source_drift_restored_from_snapshot": self.drift,
                "resources": "original baseline resource paths; frozen Python source bytes"}


def code_provider(agent, gateway, driver):
    """Original recorded gateway transport, returning generated Python programs."""
    from homebody.vlm.api import OpenAiApi, key, redact
    from homebody.vlm.deepseek import DeepSeekApi
    from homebody.vlm.provider import ProviderError

    class CodeGateway(DeepSeekApi):
        def generate(self, prompt, *, images, names, attempt, tick, cancelled):
            del names
            prepared, context = self.prepare(prompt, images)
            body = OpenAiApi.request(self, prepared, images, ())
            body.pop("response_format", None)
            body.update(model=self.model, max_tokens=self.max_tokens, stream=True,
                        stream_options={"include_usage": True},
                        thinking={"type": self.thinking})
            if self.thinking == "enabled":
                body["reasoning_effort"] = self.reasoning
            headers = {"Content-Type": "application/json",
                       "Authorization": "Bearer " + key("FEDE_API_KEY")}
            metadata = {"request_model": self.model, "thinking": self.thinking,
                        "reasoning_effort": self.reasoning if self.thinking == "enabled" else None,
                        "max_tokens": self.max_tokens, "image_count": len(images),
                        "context": context, "decision_status": "error", "policy": "ASPIRE Python"}
            try:
                reply = driver.gateway_request(
                    "ASPIRE DeepSeek API", gateway["endpoint"], headers, body,
                    gateway=gateway, prompt=prepared, attempt=attempt,
                    timeout=self.settings.timeout, tick=tick, cancelled=cancelled,
                    redacted=redact(body, images), inputs=images)
                choice = reply["choices"][0]
                message = choice["message"]
                content = message.get("content")
                metadata.update(response_model=reply.get("model"), usage=reply.get("usage"),
                                finish_reason=choice.get("finish_reason"))
                reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                (attempt / "reasoning.txt").write_text(
                    reasoning if isinstance(reasoning, str) else json.dumps(reasoning))
                (attempt / "content.txt").write_text(content if isinstance(content, str) else "")
                if not isinstance(content, str):
                    raise ProviderError("ASPIRE reply contains no Python text")
                if choice.get("finish_reason") == "length":
                    raise ProviderError("ASPIRE program exceeded the original output-token ceiling")
                blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
                code = "\n\n".join(blocks).strip() if blocks else content.strip()
                (attempt / "program.py").write_text(code + "\n")
                metadata["decision_status"] = "ok"
                return code
            except (KeyError, IndexError, TypeError) as error:
                raise ProviderError("ASPIRE gateway reply has no valid text choice") from error
            finally:
                if attempt.is_dir():
                    write(attempt / "provider.json", metadata)

    api = CodeGateway(agent)
    api.URL, api.model = gateway["endpoint"], driver.MODEL
    api.thinking, api.reasoning = gateway["thinking"], gateway["reasoning_effort"]
    api.max_tokens = api.output_ceiling = gateway["max_output_tokens"]
    return api


def make_session_class(base_session):
    """Build the benchmark port after frozen runtime imports are installed."""
    from cap_harness.registry import ToolRegistry
    from cap_harness.runtime import ProgramExecutor
    from homebody.primitives.actions import PhysicsInvalid
    from homebody.session.session import hand_status, prompted
    from homebody.session.sorting import BudgetExceeded
    from homebody.skills.contract import COMMON_FAILURES
    from homebody.skills.registry import REGISTRY
    from homebody.vlm.observations import annotations, model_observation, rounded
    from homebody.vlm.provider import Cancelled, Decision, ProviderError

    class AspireSession(base_session):
        """A code policy with ASPIRE's validator, namespace, execution and call traces."""

        def _tools(self):
            names = (*REGISTRY, "wait", "done", "skip", "get_observation")
            registry = ToolRegistry(shared_public_names=names, public_extension_allowlist=())

            def bind_skill(name):
                def skill(arguments=None, **kwargs):
                    args = {} if arguments is None else dict(arguments)
                    args.update(kwargs)
                    return self._skill(name, args)
                skill.__doc__ = REGISTRY[name].PROMPT.format_map(vars(self.settings))
                return skill

            for name in REGISTRY:
                skill = bind_skill(name)
                registry.register(skill, name=name, public=True, layer="benchmark skill",
                                  capability=f"original G1 {name} physical skill")

            def wait(seconds=1.0):
                """Advance original scanner/conveyor physics for 0.02 to 12 seconds."""
                return self._skill("wait", {"seconds": seconds})

            def done(summary="All supply slots cleared"):
                """Claim completion; refused until all 32 parcels are physically verified."""
                return self._skill("done", {"summary": summary})

            def skip(reason):
                """Abandon the entire episode with a nonempty textual reason."""
                return self._skill("skip", {"reason": reason})

            def get_observation():
                """Return current public sensor metadata and native scanner feedback."""
                self.check_budget()
                frame = self.observed.snapshot()
                return {"observation": rounded(model_observation(frame)),
                        "scanner": self._task_monitor.status(),
                        "hands": {side: hand_status(side, self.context.carried.get(side))
                                  for side in ("left", "right")}}

            for function in (wait, done, skip, get_observation):
                registry.register(function, public=True, layer="benchmark control",
                                  capability="original continuous episode contract")
            return registry

        def _skill(self, name, arguments):
            self.check_budget()
            if self.controls.cancel.is_set():
                raise Cancelled("Task stopped by operator")
            if self._aspire_end is not None or self._task_monitor.complete():
                return {"skill": name, "code": "EPISODE_COMPLETE", "ok": True}
            if self._aspire_actions >= self._aspire_max_actions:
                raise BudgetExceeded("step_limit")
            self._aspire_actions += 1
            step = self._aspire_actions - 1
            frame = self.observed.snapshot()
            decision = Decision("ASPIRE generated program tool call", name, arguments)
            self.recorder.event("decision", step=step, epoch=frame.epoch,
                                sequence=frame.sequence, simulation_time=self.backend.time,
                                decision=decision, policy="ASPIRE")
            self.update("Executing", f"ASPIRE {name}")
            if name == "done":
                summary = arguments.get("summary", "")
                if not isinstance(summary, str):
                    raise ProviderError("done.summary must be text")
                if self._task_monitor.complete():
                    self._aspire_end = {"status": "verified_complete", "model_claim": summary}
                    result = {"skill": name, "code": "OK", "message": summary}
                else:
                    result = self._task_monitor.refuse_done()
            elif name == "skip":
                reason = arguments.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise ProviderError("skip.reason must be nonempty text")
                self._aspire_end = {"status": "abandoned", "reason": reason}
                result = {"skill": name, "code": "ABANDONED", "message": reason}
            elif name == "wait":
                result = self._task_monitor.wait(arguments, self)
            else:
                if arguments.get("hand") in ("left", "right"):
                    self.view_side = arguments["hand"]
                result = plain(self.runner.run(name, arguments, frame))
            self.history.append({"base_pose": frame.base_pose.tolist(),
                                 "decision": plain(decision), "epoch": frame.epoch,
                                 "frame_sequence": frame.sequence, "result": prompted(result)})
            self.recorder.event("result", step=step, simulation_time=self.backend.time,
                                result=result, policy="ASPIRE")
            if result.get("code") == "PHYSICS_INVALID":
                self._aspire_physics_error = result.get("message", "Invalid physics")
                raise PhysicsInvalid(self._aspire_physics_error)
            self.check_budget()
            return {**result, "ok": result.get("code") == "OK"}

        def prompt(self, task, frame):
            settings = vars(self.settings)
            instructions = (Path(sys.modules[base_session.__module__].__file__).parents[1] /
                            "vlm/agent_prompt.md").read_text().format_map(settings)
            instructions = instructions.split("\nReply with one JSON object:", 1)[0]
            instructions = instructions.replace("one skill per turn,", "using generated Python,")
            instructions = instructions.replace(
                "Decide from this prompt and the four attached images only:",
                "Use this public sensor context and the four attached images:")
            steps = "\n".join(json.dumps(rounded(entry)) for entry in self.history)
            library = "\n\n".join(self._aspire_library.values())
            return "\n\n".join((
                "You are the ASPIRE code-as-policy agent. Return only executable Python, optionally "
                "inside a python fence. Your program runs in upstream ASPIRE ProgramExecutor with "
                "the following ToolRegistry public namespace. You may define reusable functions, "
                "use loops/conditionals and import math. No other imports, private attributes or "
                "robot/backend access are available. Call tools directly, such as "
                "r = pick(point_normalized_1000=[500, 500], hand='right'). Results are mappings; "
                "inspect r['code'] or r['ok']. Use print for concise reasoning/results. Tool "
                "refusals can be recovered with a materially changed observed action. "
                "Image clicks refer to the latest four provided images; after motion changes "
                "the view, end the program to obtain new images before selecting another click. "
                "A program may combine actions whose arguments remain valid from returned evidence. "
                "Completion is the unchanged all-parcel scanner/evaluator contract. "
                "Each tool action counts against the original 256-step episode budget.",
                self._aspire_workflow,
                instructions,
                self._aspire_registry.render_docs(),
                "All skills may refuse with: " + ", ".join(COMMON_FAILURES),
                "Initial-scene memory:\n" + annotations(self.semantic_context),
                "Hands now: " + "; ".join(hand_status(side, self.context.carried.get(side))
                                           for side in ("left", "right")),
                "Current task:\n" + task,
                "Current observation:\n" + json.dumps(model_observation(frame)),
                "Recent steps, oldest first:\n" + (steps or "none"),
                "Discovered function library from this episode (already available):\n" +
                (library or "none"),
                "Recent ASPIRE program results:\n" + json.dumps(self._aspire_program_history[-12:]),
                self._task_monitor.prompt(),
                "Per-item remaining budget:\n" + json.dumps(self._task_budget.remaining()),
                "Remaining original physical-action steps: " +
                str(self._aspire_max_actions - self._aspire_actions)))

        def _execute_program(self, source):
            # Bound generated Python computation; native motion remains under the
            # original action/simulation/wall guards. No alternative interpreter.
            events = 0
            previous = sys.gettrace()

            def guard(frame, event, arg):
                nonlocal events
                if frame.f_code.co_filename != "<generated-program>":
                    return None
                if event == "line":
                    events += 1
                    if events % 100 == 0:
                        self.check_budget()
                    if events > 1000000:
                        raise RuntimeError("ASPIRE generated Python computation limit exceeded")
                return guard

            combined = "\n\n".join((*self._aspire_library.values(), source))
            try:
                sys.settrace(guard)
                result = ProgramExecutor(self._aspire_registry).execute_program(combined)
            finally:
                sys.settrace(previous)
            if result.ok:
                for node in ast.parse(source).body:
                    if isinstance(node, ast.FunctionDef):
                        self._aspire_library[node.name] = ast.get_source_segment(source, node)
            return result

        def run_task(self, task, *, budget=None, monitor=None, camera_warmup_seconds=0.0):
            if budget is None or monitor is None or camera_warmup_seconds:
                raise ValueError("ASPIRE comparator requires the original continuous task contract")
            self._task_budget, self._task_monitor = budget, monitor
            task_dir = self.recorder.start_task(task, self.backend.epoch)
            started_wall, started_sim, started_epoch = time.monotonic(), self.backend.time, self.backend.epoch
            outcome = {"status": "error", "steps": 0, "model_claim": None, "policy": "ASPIRE",
                       "upstream_executor": "cap_harness.runtime.ProgramExecutor",
                       "upstream_registry": "cap_harness.registry.ToolRegistry"}
            self._aspire_actions = 0
            self._aspire_max_actions = min(self.settings.agent.max_steps, budget.max_steps)
            self._aspire_end = self._aspire_physics_error = None
            self._aspire_library, self._aspire_program_history = {}, []
            self._aspire_workflow, workflow_sources = workflow_instructions()
            self._aspire_registry = self._tools()
            (task_dir / "aspire_tool_api.md").write_text(self._aspire_registry.render_docs())
            (task_dir / "aspire_workflow.md").write_text(self._aspire_workflow + "\n")
            write(task_dir / "aspire_workflow_sources.json", workflow_sources)
            self.history.append({"operator_task": task})
            try:
                if self.requires_reset:
                    raise PhysicsInvalid(self._physics_fault[1])
                self.backend.set_evaluation_sink(self.recorder.physics)
                for program_index in range(self._aspire_max_actions):
                    self.check_budget()
                    if monitor.complete():
                        outcome["status"] = "verified_complete"
                        break
                    if self.controls.cancel.is_set():
                        raise Cancelled("Task stopped by operator")
                    if self._aspire_actions >= self._aspire_max_actions:
                        outcome["status"] = "step_limit"
                        break
                    frame = self.observed.snapshot()
                    images = self.recorder.agent_images(frame)
                    prompt = self.prompt(task, frame)
                    self.recorder.event("decision_requested", step=program_index,
                                        epoch=frame.epoch, sequence=frame.sequence,
                                        simulation_time=frame.time,
                                        images=[path.relative_to(self.recorder.path) for path in images],
                                        policy="ASPIRE")
                    self.update("Thinking")
                    budget.decisions += 1
                    attempt = task_dir / "decisions" / f"program-{program_index:03d}"
                    source = self.decide(prompt, images, tuple(self._aspire_registry), attempt)
                    self.check_budget()
                    if self.controls.cancel.is_set() or frame.epoch != self.backend.epoch:
                        raise Cancelled("Program invalidated before execution")
                    self.update("Executing", "ASPIRE generated Python")
                    execution = self._execute_program(source)
                    record = plain(execution)
                    write(attempt / "aspire_execution.json", record)
                    self._aspire_program_history.append({"program": program_index,
                        "ok": execution.ok, "result": record.get("result"),
                        "stdout": execution.stdout[-8000:], "error": record.get("error"),
                        "tool_calls": [dict(tool=call.tool, ok=call.ok,
                                            error_message=call.error_message) for call in execution.calls]})
                    self.recorder.event("aspire_program", program_index=program_index,
                                        execution=record, simulation_time=self.backend.time)
                    if self._aspire_physics_error:
                        raise PhysicsInvalid(self._aspire_physics_error)
                    self.check_budget()
                    if self._aspire_end is not None:
                        outcome.update(self._aspire_end)
                        break
                else:
                    outcome["status"] = "step_limit"
                if monitor.complete():
                    outcome["status"] = "verified_complete"
            except PhysicsInvalid as error:
                self.physics_failed(error)
                outcome.update(status="physics_invalid", reason=str(error), requires_reset=True)
            except Cancelled as error:
                reason = error.reason if isinstance(error, BudgetExceeded) else budget.exceeded()
                outcome.update(status="budget_exhausted" if reason else "cancelled",
                               reason=str(error), **({"budget_reason": reason} if reason else {}))
            except ProviderError as error:
                reason = budget.exceeded()
                outcome.update(status="budget_exhausted" if reason else "provider_error",
                               reason=str(error), **({"budget_reason": reason} if reason else {}))
            except KeyboardInterrupt:
                outcome.update(status="interrupted", reason="KeyboardInterrupt")
                raise
            except Exception as error:
                outcome.update(status="error", reason=f"{type(error).__name__}: {error}",
                               traceback=traceback.format_exc())
                raise
            finally:
                outcome.update(steps=self._aspire_actions,
                               model_programs=len(self._aspire_program_history),
                               discovered_functions=sorted(self._aspire_library),
                               verification=monitor.status(), budget=budget.report())
                self._task_budget = self._task_monitor = None
                cleanup_errors = []
                try:
                    self._halt(outcome["status"])
                except Exception as error:
                    cleanup_errors.append(f"{type(error).__name__}: {error}")
                final_state = None
                try:
                    final_state = self.backend.evaluation_state()
                    self.recorder.physics(final_state)
                except Exception as error:
                    cleanup_errors.append(f"{type(error).__name__}: {error}")
                self.backend.set_evaluation_sink(None)
                if cleanup_errors:
                    outcome.update(status="error", status_before_cleanup=outcome["status"],
                                   cleanup_error="; ".join(cleanup_errors))
                outcome["verification"] = monitor.status()
                terminal_valid = bool(final_state is not None and final_state["physics_valid"] and
                                      final_state["robot_upright"] and not final_state["warnings"] and
                                      self.backend.epoch == started_epoch and not self.requires_reset)
                outcome["terminal_physics_valid"] = terminal_valid
                if terminal_valid and monitor.complete():
                    if outcome["status"] != "verified_complete":
                        outcome["status_before_verification"] = outcome["status"]
                    outcome["status"] = "verified_complete"
                outcome.update(wall_seconds=time.monotonic() - started_wall,
                               simulation_seconds=self.backend.time - started_sim)
                self.recorder.end_task(outcome)
                if not self.requires_reset:
                    self.update(outcome["status"], outcome.get("reason") or "")
            return outcome

    return AspireSession


def worker(spec_path):
    spec = read(spec_path)
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    frozen = FrozenRuntime(spec.get("baseline_root", BASELINE)).install()
    driver = frozen.driver()
    sys.path.insert(0, str(ASPIRE / "src"))
    from homebody.session import session as session_module
    from homebody.session.settings import Settings
    from dataclasses import replace
    # Resources stay at their authored locations. Check live resource-derived
    # settings against the original recorder's complete frozen settings object.
    expected_settings = spec.get("native_settings")
    settings = Settings.load(BENCHMARK / "configs/simulation.toml",
                             scene=Path(spec["scope"]["scene"]))
    settings = replace(settings, agent=replace(settings.agent, model="deepseek", busy_retries=2,
                       timeout=spec["provider"]["timeout_s"],
                       max_steps=spec["budget_per_episode"]["max_steps"]),
                       camera=replace(settings.camera, width=640, height=480,
                                      observer_width=960, observer_height=540))
    if expected_settings is not None and plain(settings) != expected_settings:
        raise ValueError("Runtime native settings differ from the original frozen episode")
    session_module.Session = make_session_class(session_module.Session)
    driver.provider = lambda agent, gateway: code_provider(agent, gateway, driver)
    original_close_resources = driver.close_resources

    def close_resources(*args, **kwargs):
        write(output / "frozen_runtime_receipt.json", frozen.receipt())
        return original_close_resources(*args, **kwargs)

    driver.close_resources = close_resources
    write(output / "frozen_runtime_receipt.json", frozen.receipt())
    write(output / "aspire_runtime_receipt.json", {
        "adapter_sha256": digest(__file__),
        "upstream_source_files": {str(ASPIRE / "src/cap_harness" / name):
                                  digest(ASPIRE / "src/cap_harness" / name)
                                  for name in ("runtime.py", "registry.py", "contracts.py")},
        "upstream_workflow_sources": workflow_instructions()[1],
        "native_settings_match_original": expected_settings is not None,
        "policy_budget_semantics": "At most 256 generated programs and 256 native skill/control actions; "
                                   "one original output/simulation/wall budget shared by the whole episode",
        "within_episode_discovery": "Successful generated helper function definitions only; "
                                    "cleared at the start of each independent episode"})
    # The original worker calls sys.exit only after its complete native teardown.
    return driver.worker(spec_path)


def _long_manifest(protocol):
    for key in ("logistics", "long_horizon", "long"):
        value = protocol.get(key)
        if isinstance(value, dict) and ("episodes" in value or "episode_specs" in value):
            return {**value, "episodes": value.get("episodes", value.get("episode_specs"))}
    if "episodes" in protocol and "budget_per_episode" in protocol:
        return protocol
    raise ValueError("Protocol must include the frozen logistics manifest")


def summarize(output):
    episodes = []
    for directory in sorted(Path(output).glob("clear_all_slots_*")):
        result = read(directory / "result.json")
        if result:
            episodes.append({"id": directory.name, "success": result.get("success", False),
                             "classification": result.get("classification"),
                             "sorted_verified": result.get("sorted_verified", 0),
                             "valid_for_success_rate": result.get("valid_for_success_rate", False),
                             "media_complete": result.get("media_complete", False)})
    return {"expected_episodes": 2, "finished_episodes": len(episodes),
            "successful_episodes": sum(entry["success"] for entry in episodes),
            "episodes": episodes}


def run_campaign(output, protocol, *, resume=False, test=False):
    """Run exactly the first two frozen original scenes, one SDK process per scene."""
    import fcntl
    from tools.fede.aspire_common import ensure_key, validate_output

    output = validate_output(output, test=test)
    output.mkdir(parents=True, exist_ok=True)
    manifest = _long_manifest(protocol)
    baseline_root = Path(protocol.get("baseline_logistics", protocol.get(
        "baseline_sources", {}).get("long", {}).get("path", BASELINE)))
    original = read(baseline_root / "campaign.json")
    if not original or manifest["episodes"] != original["episodes"][:2]:
        raise ValueError("Long comparator must use the first two exact original episode specs")
    for key in ("provider", "budget_per_episode", "task_id", "protocol", "judgement_profile"):
        if manifest.get(key) != original.get(key):
            raise ValueError(f"Original long-horizon configuration changed: {key}")
    FrozenRuntime(baseline_root)  # Verify preserved source blobs without importing SDK.
    ensure_key()
    sdk = Path(protocol.get("isaac_python", SDK_PYTHON))
    if not os.access(sdk, os.X_OK):
        raise ValueError("Validated original Isaac SDK Python is unavailable")
    with (output / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = output / "campaign.json"
        campaign = {**manifest, "agent": "ASPIRE benchmark port",
                    "baseline_root": str(baseline_root), "adapter_sha256": digest(__file__)}
        if saved.exists():
            if not resume or read(saved) != campaign:
                raise ValueError("ASPIRE logistics campaign exists or its frozen implementation changed")
        else:
            write(saved, campaign)
        for episode_spec in manifest["episodes"]:
            episode = output / episode_spec["id"]
            if (episode / "result.json").is_file():
                retained = read(episode / "result.json")
                if retained.get("spec", {}).get("scope") != episode_spec["scope"]:
                    raise ValueError("Retained result has a different original parcel scope")
                continue
            if (episode / "process.json").exists():
                raise RuntimeError("Prior ASPIRE native launch is unresolved; inspect it before resuming")
            episode.mkdir(parents=True, exist_ok=True)
            spec = {**episode_spec, "output": str(episode), "baseline_root": str(baseline_root),
                    "provider": manifest["provider"],
                    "budget_per_episode": manifest["budget_per_episode"],
                    "native_settings": manifest.get("native_settings")}
            launch = episode / "launch.json"
            write(launch, spec)
            environment = dict(os.environ)
            environment.update(LOGISTICS_ISAAC_PYTHON=str(sdk), SIM_GPU=str(spec["gpu"]),
                               PYTHONUNBUFFERED="1",
                               PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT),
                                                          environment.get("PYTHONPATH", ""))))
            for variable, path in {
                "LOGISTICS_KIT_CACHE_ROOT": "kit_cache", "LOGISTICS_KIT_SCRATCH_ROOT": "kit_scratch",
                "LOGISTICS_KIT_OMNI_CONFIG_ROOT": "kit_cache/omni-config",
                "LOGISTICS_KIT_OMNI_CACHE_ROOT": "kit_cache/kit-cache",
                "LOGISTICS_KIT_INSTANCE_ROOT": "kit_instance",
            }.items():
                environment[variable] = str(episode / path)
            command = ["env", "-u", "BASH_ENV", "bash",
                       str(BENCHMARK / "tools/run_isaac_python.sh"), str(Path(__file__).resolve()),
                       "--worker", str(launch)]
            write(output / "status.json", {"status": "running", "pid": os.getpid(),
                                           "current": spec["id"], **summarize(output)})
            with (episode / "console.log").open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                write(episode / "process.json", {"pid": process.pid, "started_unix": time.time()})
                try:
                    code = process.wait(timeout=manifest["budget_per_episode"]["wall_seconds"] + 600)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        code = process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        code = process.wait()
                    if not (episode / "result.json").exists():
                        write(episode / "result.json", {"spec": spec, "success": False,
                            "classification": "infrastructure_incomplete", "valid_for_success_rate": False,
                            "error": "ASPIRE native worker interrupted or wall guard exceeded"})
                    raise
                write(episode / "process.json", {"pid": process.pid, "returncode": code})
                if not (episode / "result.json").exists():
                    write(episode / "result.json", {"spec": spec, "success": False,
                        "classification": "infrastructure_incomplete", "valid_for_success_rate": False,
                        "error": "ASPIRE native worker exited without a result", "returncode": code})
            write(output / "summary.json", summarize(output))
        summary = summarize(output)
        write(output / "summary.json", summary)
        write(output / "status.json", {"status": "complete", "pid": os.getpid(), **summary})
        return 0 if summary["finished_episodes"] == 2 else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.protocol is None or args.output is None:
        parser.error("--protocol and --output are required")
    return run_campaign(args.output, read(args.protocol), resume=args.resume, test=args.test)


if __name__ == "__main__":
    raise SystemExit(main())
