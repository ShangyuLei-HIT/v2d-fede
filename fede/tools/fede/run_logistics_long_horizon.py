"""Four independent, single-episode evaluations of the existing all-parcel task.

Each scene gets one native Isaac process and one Session.run_task call. The scope
is every authored parcel, never a five-parcel sample. Planning needs no SDK/key.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time
import tomllib
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "assets/real2sim/logistics_sorting_benchmark"
MODEL = "deepseek-v4.1-flash"
SCENES = ("logistics_sorting_isaac", *(f"logistics_sorting_isaac_hifi_full_{i:02d}"
                                       for i in range(1, 4)))
DEFAULT_OUTPUT = ROOT / "runs/fede/logistics_clear_all_slots_4x1_20261022"
DEFAULT_CONFIG = ROOT / "configs/fede/robotwin_deepseek_quality.toml"
DEFAULT_BUDGET = {"max_steps": 256, "max_tokens": 262144,
                  "simulation_seconds": 4800.0, "wall_seconds": 14400.0}


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ids(values, source):
    identities = [entry["id"] if isinstance(entry, dict) else entry for entry in values]
    if (not identities or any(not isinstance(key, str) or not key for key in identities)
            or len(identities) != len(set(identities))):
        raise ValueError(f"Invalid or duplicate parcel identities in {source}")
    return identities


def scene_scope(scene):
    """Fail closed if any authored source would omit an object from scoring."""
    scene = Path(scene).resolve()
    task = read(scene / "task_scene.json")
    semantics = read(scene / "semantics.json")
    manifest = read(scene / "parcel_manifest.json")
    native = read(scene / "isaac_manifest.json")
    if not all(isinstance(value, dict) for value in (task, semantics, native)):
        raise ValueError(f"Missing or invalid scene sidecars: {scene}")
    if not isinstance(manifest, list):
        raise ValueError(f"Invalid parcel manifest: {scene}")  # noqa: TRY004 - malformed file content.
    sources = {
        "task_scene.movable_entities": _ids(task.get("movable_entities", []), "movable_entities"),
        "task_scene.logistics_cycle.parcels": _ids(
            task.get("logistics_cycle", {}).get("parcels", []), "logistics_cycle.parcels"),
        "semantics.parcels": _ids([entry for entry in semantics.get("entities", [])
                                   if entry.get("category") == "parcel"], "semantics.parcels"),
        "parcel_manifest": _ids(manifest, "parcel_manifest"),
        "isaac_manifest.objects": _ids(list(native.get("objects", {})), "isaac.objects"),
    }
    parcels = sources["task_scene.movable_entities"]
    if any(set(values) != set(parcels) for values in sources.values()):
        raise ValueError(f"Parcel scope mismatch: {scene}; counts="
                         f"{ {key: len(values) for key, values in sources.items()} }")
    stage = scene / native.get("stage_file", "scene.usda")
    if not stage.is_file():
        raise ValueError(f"Native stage missing: {stage}")
    slots = [entry["id"] for entry in semantics.get("entities", [])
             if entry.get("category") == "fixture" and any(
                 name in entry["id"] for name in ("trough", "supply", "feed_slot"))]
    if not slots:
        raise ValueError(f"No authored supply fixture in {scene}")
    return {"complete": True, "parcel_ids": parcels, "parcel_count": len(parcels),
            "supply_fixtures": slots, "sources": sources,
            "scene": str(scene), "stage": str(stage),
            "hashes": {name: sha256(scene / name) for name in (
                "task_scene.json", "semantics.json", "parcel_manifest.json", "isaac_manifest.json")},
            "stage_sha256": sha256(stage),
            "rule": "All authored parcels in every supply fixture; no sampled subset"}


def provider_config(path):
    config = tomllib.loads(Path(path).read_text())["generation"]
    if config.get("model") != MODEL or config.get("provider") != "openai-compatible":
        raise ValueError(f"Expected real openai-compatible provider and model {MODEL}")
    endpoint = config["endpoint"].rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    parsed = urlsplit(endpoint)
    if (parsed.scheme != "https" or not parsed.netloc or parsed.username is not None
            or parsed.query or parsed.fragment):
        raise ValueError("Provider endpoint must be HTTPS without embedded credentials/query")
    verify = bool(config.get("verify_tls", True))
    if not verify and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Unverified TLS is only permitted for the configured loopback gateway")
    if any(name in config for name in ("api_key", "authorization", "headers")):
        raise ValueError("Literal provider credentials are forbidden")
    thinking = os.environ.get("FEDE_OPENAI_THINKING_TYPE", config.get("thinking_type", "disabled"))
    if thinking not in {"enabled", "disabled"}:
        raise ValueError("FEDE_OPENAI_THINKING_TYPE must be enabled or disabled")
    return {"model": MODEL, "endpoint": endpoint, "http_host": config.get("http_host"),
            "verify_tls": verify, "use_proxy": bool(config.get("use_proxy", True)),
            "api_key_env": "FEDE_API_KEY", "thinking": thinking, "reasoning_effort": "max",
            "timeout_s": float(config.get("provider_timeout_s", 180)),
            "max_output_tokens": int(config.get("max_output_tokens", 4096))}


def make_plan(config=DEFAULT_CONFIG, *, budgets=None, gpu=0):
    budget = {**DEFAULT_BUDGET, **(budgets or {})}
    for key, value in budget.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid episode budget {key}")
        if key in {"max_steps", "max_tokens"} and type(value) is not int:
            raise ValueError(f"Episode budget {key} must be integer")
    protocol = read(BENCHMARK / "tasks/physical_sorting_v2.json")
    if protocol.get("protocol") != "continuous":
        raise ValueError("Existing physical_sorting_v2 continuous protocol unavailable")
    return {"schema": "fede.logistics_clear_all_slots.v1", "model": MODEL,
            "task_id": "physical_sorting_v2", "protocol": "continuous",
            "task_source": str(BENCHMARK / "tasks/physical_sorting_v2.json"),
            "task_sha256": sha256(BENCHMARK / "tasks/physical_sorting_v2.json"),
            "provider": provider_config(config), "budget_per_episode": budget,
            "episodes": [{"id": f"clear_all_slots_{i:02d}", "scene_name": name,
                          "scope": scene_scope(BENCHMARK / name), "repeat": 1, "gpu": gpu}
                         for i, name in enumerate(SCENES, 1)],
            "expected_episodes": 4, "jobs": 1, "rsi": False,
            "one_environment_per_episode": True, "run_task_calls_per_episode": 1,
            "no_reset_between_parcels": True, "judgement_profile": "realistic_v1",
            "termination": "all native pickup/scan/removal verified, or first terminal failure, "
                           "lost/disposed parcel, safety fault, skip, or episode budget",
            "runner_sha256": sha256(__file__)}


def termination_failure(evaluator):
    """A resolved/lost/disposed queue is never a successful cleared supply slot."""
    v3 = evaluator.v3
    if v3.invalid:
        return {"reason": "invalid_native_evidence", "infrastructure": True,
                "evidence": sorted(v3.invalid)}
    if v3.fall is not None:
        return {"reason": "robot_fall", "infrastructure": False}
    if any(event.get("type") == "contact" and
           event.get("evidence", {}).get("contact_level") == "L3" for event in v3.events):
        return {"reason": "safety_critical", "infrastructure": False}
    contacts = getattr(v3, "contacts", None)
    if contacts is not None and contacts.active:
        from logistics_benchmark.judgement.contact import classify_contact
        for (group, entity), samples in contacts.active.items():
            verdict = classify_contact(samples, contacts.config, group=group,
                                       previous_l2_times=contacts.l2_times)
            if verdict["level"] == "L3":
                return {"reason": "safety_critical", "infrastructure": False,
                        "active_contact": {"entity": entity, **verdict}}
    if v3.lost:
        return {"reason": "parcel_lost", "infrastructure": False,
                "parcels": sorted(v3.lost)}
    if v3.disposed:
        return {"reason": "parcel_disposed", "infrastructure": False,
                "parcels": sorted(v3.disposed)}
    return None


def verified_all(evaluator, parcels):
    report = evaluator.report()
    evidence = report.get("per_parcel", {})
    return (not termination_failure(evaluator) and report.get("success") is True
            and set(evidence) == set(parcels)
            and all(all(evidence[key].get(field) is True for field in ("picked", "scanned", "sorted"))
                    for key in parcels))


def instruction(parcels):
    return ("Complete the existing continuous logistics sorting task in ONE environment. "
            "Empty ALL supply troughs/slots: physically pick every authored parcel, place it "
            "label upwards in the conveyor scan area, and let the native scanner and belt scan "
            "and transport it out. Continue with the next parcel until ALL " + str(len(parcels)) +
            " parcels are verified removed. Choose a feasible observed parcel each time; this "
            "inventory is not a required picking order: " + ", ".join(parcels) + ". "
            "Keep hands and belt clear before the next parcel. Use full task history and live "
            "scanner feedback. An unsuccessful action may be recovered; a lost/disposed parcel, "
            "robot fall, or critical safety fault terminates the ENTIRE episode. skip abandons "
            "the entire episode. done is refused until every parcel has verified physical "
            "pickup, native scan, and conveyor removal. Never finish after just one parcel.")


def queue_goal(backend, evaluator, parcels, settings):
    from homebody.session.sorting import ScannerGoal

    class AllSlotsGoal(ScannerGoal):
        def __init__(self):
            super().__init__(backend, parcels[0], settings)

        def status(self):
            cycle = backend.logistics_status()
            fields = ("state", "scanned", "removed", "scan_phase", "blocking_condition",
                      "scan_attempted", "scan_attempts", "in_scan_window", "last_rejection_reason",
                      "transport_fault", "rejection_reason")
            entries = {identity: {key: cycle.get("parcels", {}).get(identity, {}).get(key)
                                   for key in fields} for identity in parcels}
            return {"parcel_count": len(parcels), "parcels": entries,
                    "verified_sorted": [p for p in parcels if p in evaluator.v3.removed],
                    "remaining": [p for p in parcels if p not in evaluator.v3.removed],
                    "belt_running": bool(cycle.get("running")), "belt_clear": bool(cycle.get("clear")),
                    "terminal_failure": termination_failure(evaluator)}

        def complete(self):
            return verified_all(evaluator, parcels)

        def prompt(self):
            return ("Live scanner/conveyor readout:\n" + json.dumps(self.status()) +
                    "\nEmpty every supply slot in this same task. done is refused until ALL "
                    "parcels have verified pickup/scan/removal. wait.seconds (0.02 to 12) "
                    "advances actual physics. skip abandons the ENTIRE episode. A null rejection "
                    "before a scan attempt means a precondition is unmet. Recover using images "
                    "and actual scanner verdicts; keep hands and belt clear before the next parcel.")

        def refuse_done(self):
            return {"skill": "done", "code": "SORT_NOT_VERIFIED",
                    "message": "All supply slots must be emptied; every parcel requires native "
                               "pickup, scan and removal. Continue this same episode.",
                    "details": self.status()}

    return AllSlotsGoal()


def gateway_request(name, url, headers, body, *, gateway, prompt, attempt, timeout,
                    tick, cancelled, redacted=None, inputs=()):
    """The HomeBody recorded SSE boundary, with explicit gateway TLS/Host routing."""
    from homebody.vlm.provider import (
        BUSY_STATUS,
        ProviderBusy,
        ProviderError,
        error_body,
        failure,
        read_stream,
        recorded_attempt,
        scrubbed,
        wait,
    )

    headers = dict(headers)
    if gateway.get("http_host"):
        headers["Host"] = gateway["http_host"]
    context = ssl.create_default_context() if gateway["verify_tls"] else ssl._create_unverified_context()
    handlers = [urllib.request.HTTPSHandler(context=context)]
    if not gateway["use_proxy"]:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    with recorded_attempt(attempt, prompt, body.get("model")):
        records = []
        for index, source in enumerate(inputs):
            destination = attempt / f"observation-{index}{source.suffix}"
            shutil.copyfile(source, destination)
            records.append({"index": index, "source": str(source), "file": destination.name})
        if records:
            write(attempt / "inputs.json", records)
        write(attempt / "request.json", redacted if redacted is not None else body)
        request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers=headers)
        outcome, connection = {}, {}
        aborted = threading.Event()

        def post():
            try:
                with opener.open(request, timeout=timeout) as response:
                    connection["response"] = response
                    if aborted.is_set():
                        return
                    if "text/event-stream" in response.headers.get("Content-Type", ""):
                        outcome["reply"] = read_stream(response, attempt / "stream.jsonl",
                                                        cancelled=aborted.is_set)
                    else:
                        outcome["reply"] = response.read().decode(errors="replace")
            except urllib.error.HTTPError as error:
                outcome.update(error=f"{name} HTTP {error.code}: {error_body(error)}",
                               busy=error.code in BUSY_STATUS)
            except (OSError, http.client.HTTPException) as error:
                outcome["error"] = f"{name} transport failed: {error}"
            except (ProviderError, ValueError) as error:
                outcome["error"] = f"{name} stream failed: {error}"

        thread = threading.Thread(target=post, name="long-horizon gateway request", daemon=True)
        thread.start()

        def poll():
            tick()
            thread.join(.02)

        try:
            wait(thread.is_alive, name, timeout, poll, cancelled)
        except BaseException:
            aborted.set()
            response = connection.get("response")
            transport = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            if transport is not None:
                try:
                    transport.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            raise
        if "error" in outcome:
            message = scrubbed(outcome["error"], headers)
            raise ProviderBusy(message) if outcome.get("busy") else failure(message)
        if "reply" not in outcome:
            raise ProviderError("Gateway request ended without a response")
        (attempt / "reply.json").write_text(outcome["reply"])
        try:
            reply = json.loads(outcome["reply"])
        except ValueError as error:
            raise ProviderError("Gateway returned invalid JSON") from error
        if not isinstance(reply, dict):
            raise ProviderError("Gateway returned no JSON object")
        return reply


def provider(agent, gateway):
    from homebody.vlm import compatible
    from homebody.vlm.deepseek import DeepSeekApi

    class GatewayDeepSeek(DeepSeekApi):
        def generate(self, *args, **kwargs):
            # This is a dedicated, single-model worker process. Restore the library
            # binding after each call; no on-disk runtime/library file is modified.
            original = compatible.run_request

            def routed_request(*request_args, **request_kwargs):
                return gateway_request(*request_args, gateway=gateway, **request_kwargs)

            compatible.run_request = routed_request
            try:
                return super().generate(*args, **kwargs)
            finally:
                compatible.run_request = original

    api = GatewayDeepSeek(agent)
    api.URL, api.model = gateway["endpoint"], MODEL
    api.thinking, api.reasoning = gateway["thinking"], gateway["reasoning_effort"]
    api.max_tokens = api.output_ceiling = gateway["max_output_tokens"]
    return api


def action_budget(backend, settings, evaluator):
    from homebody.session.sorting import ParcelBudget

    class EpisodeBudget(ParcelBudget):
        def __init__(self):
            super().__init__(backend, settings)
            self.policy_seconds, self.policy_started = 0.0, None
            self.terminal_failure = None

        def action_seconds(self):
            active = backend.time - self.policy_started if self.policy_started is not None else 0.0
            return max(0.0, backend.time - self.started_sim - self.policy_seconds - active)

        def exceeded(self):
            self._usage()
            self.terminal_failure = self.terminal_failure or termination_failure(evaluator)
            if self.terminal_failure:
                return self.terminal_failure["reason"]
            if time.monotonic() - self.started_wall >= settings.wall_seconds:
                return "wall_time_budget"
            if self.action_seconds() >= settings.simulation_seconds:
                return "simulation_time_budget"
            if self.tokens + self._active_tokens >= settings.max_tokens:
                return "output_token_budget"
            return None

        def remaining(self):
            remaining = super().remaining()
            remaining["simulation_seconds"] = round(max(0.0, settings.simulation_seconds -
                                                         self.action_seconds()), 2)
            return remaining

        @contextmanager
        def policy_decision(self):
            self.policy_started = backend.time
            try:
                yield
            finally:
                self.policy_seconds += backend.time - self.policy_started
                self.policy_started = None

        def report(self):
            return {**super().report(), "action_simulation_seconds": self.action_seconds(),
                    "policy_simulation_seconds": self.policy_seconds,
                    "terminal_failure": self.terminal_failure,
                    "note": "One fixed episode budget; policy simulation time is reported but excluded "
                            "from action time. No per-parcel reset or budget replenishment."}

    return EpisodeBudget()


def safe_error(error):
    message = f"{type(error).__name__}: {error}"
    for variable in ("FEDE_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        if value := os.environ.get(variable):
            message = message.replace(value, "[redacted]")
    return message


def close_resources(output, recorder, native_video, backend, exit_code):
    """A failed encoder/frame drain must still close this episode's Kit process."""
    errors = {}
    if recorder is not None:
        try:
            recorder.close()
        except Exception as error:  # noqa: BLE001 - retain drain error and still close Kit.
            errors["recorder"] = safe_error(error)
            exit_code = 1
    if native_video is not None:
        try:
            native_video.close(raise_on_failure=False)
        except Exception as error:  # noqa: BLE001 - retain encoder error and still close Kit.
            errors["native_video"] = safe_error(error)
    result = read(output / "result.json", {})
    video = read(recorder.path / "native_room.json", {}) if recorder else {}
    media_complete = (video.get("encoder_return_code") == 0
                      and video.get("frames", 0) > 0 and video.get("nonempty_rgb_frames", 0) > 0
                      and not video.get("encoder_error") and not video.get("encoder_timeout")
                      and isinstance(video.get("video_file"), str)
                      and Path(video["video_file"]).is_file())

    def record_finalization():
        if result:
            result.update(finalization_errors=errors, media_complete=bool(media_complete))
            if "recorder" in errors:
                result.update(success=False, task_success=False, all_slots_cleared=False,
                              classification="infrastructure_incomplete", valid_for_success_rate=False)
            write(output / "result.json", result)
            write(output / "status.json", {"status": "finished", "classification": result["classification"],
                  "success": result.get("success", False), "media_complete": result["media_complete"],
                  "sorted_verified": result.get("sorted_verified", 0), "finalization_errors": errors})
        write(output / "finalization.json", {"errors": errors, "media_complete": bool(media_complete)})

    try:
        record_finalization()
    finally:
        if backend is not None:
            try:
                backend.close(exit_code=exit_code)
            except Exception as error:  # noqa: BLE001 - record native cleanup failure.
                errors["backend"] = safe_error(error)
                record_finalization()
                exit_code = 1
    return exit_code


def worker(spec_path):
    # Imports stay below --plan-only so planning never starts the simulator.
    import numpy as np

    from homebody.helpers.kinematics import Arm
    from homebody.session.recorder import Recorder
    from homebody.session.session import Session
    from homebody.session.settings import Settings
    from homebody.session.sorting import SortingSettings
    from homebody.ui.console import Controls
    from homebody.vlm.observations import semantic_prior
    from logistics_benchmark.evaluator import SortingEvaluator
    from logistics_benchmark.tools.record_isaac_conveyor import NativeFixtureRecorder
    from logistics_benchmark.tools.record_isaac_scene import NativeSceneBackend

    spec = read(spec_path)
    output, scene = Path(spec["output"]), Path(spec["scope"]["scene"])
    backend = recorder = native_video = None
    exit_code = 1
    try:
        if scene_scope(scene) != spec["scope"]:
            raise RuntimeError("Scene scope or source hashes changed after planning")
        if not os.environ.get("FEDE_API_KEY"):
            raise RuntimeError("FEDE_API_KEY is required; credentials are never loaded from files")
        os.environ.update(DEEPSEEK_API_KEY=os.environ["FEDE_API_KEY"],
                          DEEPSEEK_BASE_URL=spec["provider"]["endpoint"], DEEPSEEK_MODEL=MODEL,
                          DEEPSEEK_MAX_TOKENS=str(spec["provider"]["max_output_tokens"]),
                          DEEPSEEK_OUTPUT_CEILING=str(spec["provider"]["max_output_tokens"]))
        settings = Settings.load(BENCHMARK / "configs/simulation.toml", scene=scene)
        budget_settings = SortingSettings(**spec["budget_per_episode"])
        settings = replace(settings, agent=replace(settings.agent, model="deepseek", busy_retries=2,
                           timeout=spec["provider"]["timeout_s"], max_steps=budget_settings.max_steps),
                           camera=replace(settings.camera, width=640, height=480,
                                          observer_width=960, observer_height=540))
        recorder = Recorder(BENCHMARK, settings, output, backend="isaac")
        (output / "runner_source.py").write_bytes(Path(__file__).read_bytes())
        write(output / "scope.json", spec["scope"])
        write(output / "status.json", {"status": "starting", "pid": os.getpid(), "session": str(recorder.path)})

        class EvaluationBackend(NativeSceneBackend):
            def __init__(self, *args, **kwargs):
                self.reset_calls = 0
                super().__init__(*args, **kwargs)

            def reset(self):
                self.reset_calls += 1
                if self.reset_calls > 1:
                    raise RuntimeError("Reset within a continuous all-slots episode is forbidden")
                return super().reset()

            def snapshot(self):
                for _ in range(8):
                    frame = super().snapshot()
                    if float(frame.rgb.std()) > 1.0:
                        return frame
                    self._frame_cache = None
                raise RuntimeError("Robot camera remained blank after bounded render-only warmup")

        backend = EvaluationBackend(BENCHMARK, settings, scene=scene, renderer="RayTracedLighting",
                                    samples=16, denoiser=False, active_gpu=0)
        first_time, first_epoch = backend.time, backend.epoch
        backend.snapshot()
        configure_rendering = backend._configure_rendering
        backend._configure_rendering = lambda: None
        try:
            native_video = NativeFixtureRecorder(
                backend, recorder.path / "native_room.mp4", 1.0, resolution=(960, 540),
                camera_position=(2.6, -3.5, 2.35), camera_target=(-.25, -.3, .68),
                focal_length=24.0, fixture_only=False, renders_per_frame=1,
                reset_accumulation=True, recording_scope="all_slots_continuous_evaluation")
        finally:
            backend._configure_rendering = configure_rendering
        backend.snapshot()
        if backend.time != first_time or backend.epoch != first_epoch:
            raise RuntimeError("Render-only camera setup advanced or reset physics")

        def third_person_frame():
            native_video.capture(force=True)
            frame = np.asarray(native_video.camera.get_rgba())[:, :, :3].copy()
            if float(frame.std()) <= 1.0:
                raise RuntimeError("Third-person camera produced a blank frame")
            return frame

        parcels = tuple(spec["scope"]["parcel_ids"])
        task_scene = read(scene / "task_scene.json")

        def new_evaluator():
            return SortingEvaluator(parcels, task="physical_sorting_v2", profile="realistic_v1",
                                    scene_config=task_scene, root=BENCHMARK)

        evaluator = new_evaluator()
        record_physics = recorder.physics
        terminal_failure = None

        def physical_evidence(row):
            nonlocal terminal_failure
            if terminal_failure is None:
                evaluator.observe(row)
                terminal_failure = termination_failure(evaluator)
            record_physics(row)

        recorder.physics = physical_evidence
        api = provider(settings.agent, spec["provider"])
        recorder.event("evaluation_protocol", spec=spec, single_task=True, fresh_process=True,
                       request_model=api.model, no_reset_between_parcels=True)
        recorder.event("simulator_metadata", **backend.isaac_metadata())
        recorder.event("trajectory_schema", **backend.trajectory_schema())
        calibration = read(BENCHMARK / "assets/robot/calibration.json")
        arms = {side: Arm(BENCHMARK / "assets/robot/g1_29dof_with_hand.urdf", side)
                for side in ("left", "right")}
        session = Session(backend, api, settings, recorder, Controls(), arms=arms,
                          jaw_samples=calibration["jaw_samples"], observer_frame=third_person_frame,
                          semantic_context=semantic_prior(scene), real_time=False)
        initial = backend.evaluation_state()
        write(recorder.path / "initial_evaluation.json", initial)
        evaluator.observe(initial)
        if set(initial.get("objects", {})) != set(parcels):
            raise RuntimeError("Native initial object inventory differs from complete parcel scope")
        budget = action_budget(backend, budget_settings, evaluator)
        decide = session.decide

        def policy_decide(*args, **kwargs):
            with budget.policy_decision():
                return decide(*args, **kwargs)

        session.decide = policy_decide
        write(output / "status.json", {"status": "running", "pid": os.getpid(),
                                       "session": str(recorder.path), "parcel_count": len(parcels)})
        outcome = session.run_task(instruction(parcels), budget=budget,
                                   monitor=queue_goal(backend, evaluator, parcels, budget_settings))
        evaluator.finish()
        failure = budget.terminal_failure or termination_failure(evaluator)
        if failure:
            outcome.update(status="infrastructure_incomplete" if failure["infrastructure"] else "task_failed",
                           reason=failure["reason"], terminal_failure=failure)
        reason = "wall_limit" if outcome.get("budget_reason") == "wall_time_budget" else outcome["status"]
        metrics = evaluator.report(ended=True, reason=reason)
        replay = new_evaluator()
        replay.observe(initial)
        replay_failure = termination_failure(replay)
        for task_path in sorted((recorder.path / "tasks").glob("task-*")):
            with (task_path / "physics.jsonl").open() as stream:
                for line in stream:
                    if replay_failure is None:
                        replay.observe(json.loads(line))
                        replay_failure = termination_failure(replay)
        replay.finish()
        replay_score = replay.report(ended=True, reason=reason)
        score_fields = ("success", "sorted_verified", "picked_verified", "scanned_verified",
                        "per_parcel", "invalid_reasons", "valid_for_success_rate")
        replay_matches = all(metrics[key] == replay_score[key] for key in score_fields)
        write(output / "score_replay.json", {"matches": replay_matches, "score": replay_score})
        integrity = (backend.reset_calls == 1 and recorder._task_count == 1
                     and backend.epoch == first_epoch and replay_matches)
        infra = (outcome["status"] in {"provider_error", "error", "cancelled", "interrupted",
                                      "infrastructure_incomplete"} or not integrity
                 or outcome.get("budget_reason") == "wall_time_budget")
        success = verified_all(evaluator, parcels) and integrity and not infra
        metrics.update(success=success, task_success=success,
                       classification="infrastructure_incomplete" if infra else
                                      "native_success" if success else "native_failure",
                       valid_for_success_rate=False if infra else metrics["valid_for_success_rate"],
                       spec=spec, session=str(recorder.path), outcome=outcome,
                       provider=spec["provider"], score_replay_matches=replay_matches,
                       reset_calls=backend.reset_calls, task_count=recorder._task_count,
                       initial_epoch=first_epoch, final_epoch=backend.epoch,
                       all_slots_cleared=success, scope_complete=True,
                       evaluator_frozen_at_first_terminal_failure=terminal_failure)
        write(output / "result.json", metrics)
        write(output / "status.json", {"status": "finished", "classification": metrics["classification"],
                                       "success": success, "sorted_verified": metrics["sorted_verified"]})
        exit_code = 0
    except BaseException as error:  # noqa: BLE001 - persist interruptions and startup failures.
        write(output / "result.json", {"spec": spec, "classification": "infrastructure_incomplete",
              "success": False, "valid_for_success_rate": False, "error": safe_error(error),
              "session": str(recorder.path) if recorder else None})
        write(output / "status.json", {"status": "finished", "classification": "infrastructure_incomplete",
                                       "error": safe_error(error)})
        print(safe_error(error), flush=True)
    finally:
        exit_code = close_resources(output, recorder, native_video, backend, exit_code)
    return exit_code


def summarize(output):
    manifest = read(output / "campaign.json")
    rows = []
    for spec in manifest["episodes"]:
        result = read(output / spec["id"] / "result.json", {})
        rows.append({"id": spec["id"], "scene_name": spec["scene_name"],
                     "parcel_count": spec["scope"]["parcel_count"],
                     "classification": result.get("classification", "pending"),
                     "success": result.get("success", False),
                     "valid_for_success_rate": result.get("valid_for_success_rate", False),
                     "sorted_verified": result.get("sorted_verified", 0),
                     "media_complete": result.get("media_complete", False),
                     "termination": result.get("outcome", {}).get("reason") or
                                    result.get("outcome", {}).get("status") or result.get("error"),
                     "session": result.get("session")})
    summary = {"expected_episodes": len(rows), "finished_episodes": sum(
        row["classification"] != "pending" for row in rows), "successful_episodes": sum(
            row["success"] for row in rows), "episodes": rows}
    write(output / "summary.json", summary)
    return summary


def campaign(args):
    import fcntl

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    with (output / ".campaign.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This long-horizon campaign already has an active driver") from error
        if args.resume:
            manifest = read(output / "campaign.json")
            if not manifest or manifest.get("runner_sha256") != sha256(__file__):
                raise RuntimeError("Resume requires the original complete plan and unchanged runner")
        else:
            budget = {key: getattr(args, key) for key in DEFAULT_BUDGET}
            manifest = make_plan(args.config, budgets=budget, gpu=args.gpu)
            manifest["created"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
            write(output / "campaign.json", manifest)
        if args.plan_only:
            write(output / "status.json", {"status": "planned", **summarize(output)})
            return 0
        if not os.environ.get("FEDE_API_KEY"):
            raise RuntimeError("FEDE_API_KEY must be supplied in the environment")
        if args.isaac_python is None or not os.access(args.isaac_python, os.X_OK):
            raise RuntimeError("Set LOGISTICS_ISAAC_PYTHON or --isaac-python to the validated SDK Python")
        environment = dict(os.environ)
        environment.update(DEEPSEEK_API_KEY=environment["FEDE_API_KEY"], DEEPSEEK_MODEL=MODEL,
                           PYTHONUNBUFFERED="1", LOGISTICS_ISAAC_PYTHON=str(args.isaac_python))
        environment["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "vendor"),
                                                    str(ROOT), environment.get("PYTHONPATH", "")])
        for spec in manifest["episodes"]:
            episode = output / spec["id"]
            if (episode / "result.json").is_file():
                previous = read(episode / "result.json")
                if (not isinstance(previous, dict) or previous.get("classification") not in {
                        "native_success", "native_failure", "infrastructure_incomplete"}
                        or previous.get("spec", {}).get("id") != spec["id"]
                        or previous.get("spec", {}).get("scope") != spec["scope"]):
                    raise RuntimeError(f"Invalid or mismatched retained result for {spec['id']}; "
                                       "inspect evidence without automatically retrying")
                continue  # Failed/infra episodes are retained, never silently retried.
            if (episode / "launch.json").is_file():
                process = read(episode / "process.json", {})
                raise RuntimeError(f"Unfinished prior launch for {spec['id']}; inspect pid "
                                   f"{process.get('pid')} before resuming. No automatic scene reset/retry.")
            episode.mkdir(parents=True, exist_ok=True)
            launch = {**spec, "output": str(episode), "provider": manifest["provider"],
                      "budget_per_episode": manifest["budget_per_episode"]}
            write(episode / "launch.json", launch)
            environment["SIM_GPU"] = str(spec["gpu"])
            # Keep this campaign's caches, SDK logs and temporary files in its evidence tree.
            environment["LOGISTICS_KIT_CACHE_ROOT"] = str(episode / "kit_cache")
            environment["LOGISTICS_KIT_SCRATCH_ROOT"] = str(episode / "kit_scratch")
            environment["LOGISTICS_KIT_OMNI_CONFIG_ROOT"] = str(episode / "kit_cache/omni-config")
            environment["LOGISTICS_KIT_OMNI_CACHE_ROOT"] = str(episode / "kit_cache/kit-cache")
            environment["LOGISTICS_KIT_INSTANCE_ROOT"] = str(episode / "kit_instance")
            write(output / "status.json", {"status": "running", "pid": os.getpid(),
                  "current": spec["id"], **summarize(output)})
            command = ["env", "-u", "BASH_ENV", "bash",
                       str(BENCHMARK / "tools/run_isaac_python.sh"), str(Path(__file__).resolve()),
                       "--worker", str(episode / "launch.json")]
            interrupted = False
            with (episode / "console.log").open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                write(episode / "process.json", {"pid": process.pid, "started_unix": time.time()})
                try:
                    code = process.wait(timeout=manifest["budget_per_episode"]["wall_seconds"] + 600)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                    interrupted = isinstance(error, KeyboardInterrupt)
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        code = process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        code = process.wait()
                    if not (episode / "result.json").exists():
                        write(episode / "result.json", {"spec": launch, "classification": "infrastructure_incomplete",
                              "success": False, "valid_for_success_rate": False,
                              "error": "Worker was interrupted or exceeded its wall guard"})
                if not (episode / "result.json").is_file():
                    write(episode / "result.json", {"spec": launch, "classification": "infrastructure_incomplete",
                          "success": False, "valid_for_success_rate": False,
                          "error": "Native worker ended without a result", "returncode": code})
            write(episode / "process.json", {"pid": process.pid, "returncode": code})
            if interrupted:
                write(output / "status.json", {"status": "interrupted", **summarize(output)})
                return 130
        write(output / "status.json", {"status": "complete", "pid": os.getpid(), **summarize(output)})
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--isaac-python", type=Path, default=os.environ.get("LOGISTICS_ISAAC_PYTHON"))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_BUDGET["max_steps"])
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_BUDGET["max_tokens"])
    parser.add_argument("--simulation-seconds", type=float, default=DEFAULT_BUDGET["simulation_seconds"])
    parser.add_argument("--wall-seconds", type=float, default=DEFAULT_BUDGET["wall_seconds"])
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.summarize:
        print(json.dumps(summarize(args.output.resolve()), ensure_ascii=False))
        return 0
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
