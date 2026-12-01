"""Native-worker factories for immutable per-round Agent resources."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD
from .schema import sha256


class FrozenNativeAgent:
    """One lazy Agent instance for one actual native physical root."""
    def __init__(self, agent, configurations, expected_hash):
        if agent not in {"cap", "aspire"} or sha256(configurations) != expected_hash:
            raise ValueError("frozen Agent resources changed")
        self.agent = agent
        self.configurations = copy.deepcopy(configurations)
        self._frozen_configurations = copy.deepcopy(configurations)
        self.resources_hash = expected_hash
        self.driver = self.key = None
        self.report_sequence = 0

    def _initialize(self, task, *, native_api=None):
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        context = getattr(guard, "task_context", None)
        if not isinstance(context, dict) or context.get("task") != task:
            raise ValueError("Agent callback requires its actual native task context")
        if self.configurations != self._frozen_configurations:
            raise ValueError("frozen Agent/Skill/memory resources drifted")
        request_path = Path(os.environ["FEDE_EAL_PROVIDER_TRACE_DIR"]).parent / "native_request.json"
        request = json.loads(request_path.read_text())
        identity = request["execution_binding"]
        if (identity["physical_episode_id"] != request["episode_context"]["episode_id"]
                or context.get("episode_context_sha256") != sha256(request["episode_context"])):
            raise ValueError("Agent root identity differs from its native launch")
        if self.driver is not None:
            if (self.key[0] != task or guard is not self._bound_guard
                    or identity != self._execution_binding
                    or request_path.resolve() != self._request_path):
                raise ValueError("a native trial cannot switch physical root, task or Agent resources")
            if getattr(self.driver, "native_api", None) is not native_api:
                raise ValueError("a native trial cannot switch its host-owned capabilities")
            return self.driver
        scene_path = Path(os.environ["FEDE_EAL_SCENE_MANIFEST"])
        if scene_path.is_dir():
            scene_path /= "scene_manifest.json"
        manifest = json.loads(scene_path.read_text())
        robot = manifest["embodiment"]["id"]
        self.key = (task, robot)
        config = copy.deepcopy(self.configurations[task + "/" + robot])
        self._bound_guard = guard
        self._execution_binding = copy.deepcopy(identity)
        self._request_path = request_path.resolve()
        config.update(trial_id=identity["physical_episode_id"],
            physical_episode_id=identity["physical_episode_id"],
            agent_revision_id=identity["agent_bundle_hash"])
        output = request_path.parent / "agent_trial"
        if self.agent == "cap":
            from .interactive_trial import InteractiveTrialDriver
            self.driver = InteractiveTrialDriver(config, output,
                **({"native_api": native_api} if native_api is not None else {}))
        else:
            from tools.fede.run_cap_continuous import generation_provider_config, _generation_backend
            from .aspire_trial import make_aspire_trial_callback
            route = generation_provider_config(config.pop("generation_config"))
            provider = _generation_backend(route,
                min(guard.budget["provider_timeout_seconds"], guard.remaining_wall()))
            self.driver = make_aspire_trial_callback(config, provider, output)
        self.output = output
        return self.driver

    def _report(self):
        if self.driver is None:
            return
        self.report_sequence += 1
        value = self.driver.report()
        for name, expected in (("physical_episode_id", self._execution_binding["physical_episode_id"]),
                               ("agent_revision_id", self._execution_binding["agent_bundle_hash"])):
            if name in value and value[name] != expected:
                raise ValueError("trial report changed its frozen " + name)
            value[name] = expected
        value.update(resources_sha256=self.resources_hash, agent=self.agent,
            report_sequence=self.report_sequence, task=self.key[0], robot=self.key[1])
        # This is a derived progress projection. Requests and revisions remain
        # independently retained as immutable artifacts.
        temporary = self.output / ".report.tmp"
        with temporary.open("w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
        os.replace(temporary, self.output / "report.json")

    def sorting_policy(self, observation):
        driver = self._initialize("logistics_sorting")
        try:
            if self.agent == "cap":
                return driver.sorting_policy(observation)
            return driver(observation)
        finally:
            self._report()

    def tote_policy(self, observation, public_task):
        driver = self._initialize("tote_exchange")
        try:
            if self.agent == "cap":
                return driver.tote_policy(observation, public_task)
            return driver(observation, public_task)
        finally:
            self._report()

    def run_sorting_program(self, native_api, public_task=None):
        if self.agent != "cap":
            raise ValueError("native full-information API is specific to FEDE offline Data Engine")
        driver = self._initialize("logistics_sorting", native_api=native_api)
        try:
            return driver.run_native_program(public_task)
        finally:
            self._report()

    def native_tote_factory(self, backend, output):
        config = self.configurations["tote_exchange/" + backend.profile["id"]]
        if self.agent != "cap" or config.get("execution_mode") != "native_api_program":
            return None
        from .tote_native_api import ToteNativeProgramPolicy
        request_path = Path(os.environ["FEDE_EAL_PROVIDER_TRACE_DIR"]).parent / "native_request.json"
        request = json.loads(request_path.read_text())
        return ToteNativeProgramPolicy(backend, self.run_tote_program, output, config["initial_contract"], request)

    def run_tote_program(self, native_api, public_task=None):
        if self.agent != "cap":
            raise ValueError("native full-information API requires the FEDE offline profile")
        driver = self._initialize("tote_exchange", native_api=native_api)
        try:
            return driver.run_native_program(public_task)
        finally:
            self._report()

    def record_native_feedback(self, feedback, *, repair=True):
        if self.driver is None:
            raise ValueError("native feedback arrived before Agent initialization")
        try:
            return self.driver.record_native_feedback(feedback, repair=repair)
        finally:
            self._report()
