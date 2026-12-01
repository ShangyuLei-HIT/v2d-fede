"""Optional EAL bridge over the live logistics PhysX backend.

The bridge records at the backend's real apply/step boundary. It never imports
archived trajectories as applied actions. Native execution and replay
certification are deliberately separate: T1 is not inferred from this adapter.
"""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

from ..adapters.base import AdapterError, NativeAction, ObservationSample, action_digest
from ..schema import EventRecord
from ..native_history_stream import history_hash as sha256, history_schema
from ..timing import timing_measure

_TRACE_ATOMS = frozenset((type(None), bool, int, float, str))


def classify_native_physical_failure(trace, error, verdict, native):
    """EAL-only classification, reusable by offline graders; legacy verdict retained.

    A finite safety stop is a task outcome only with a fully committed trace and
    valid contact readbacks. It must not conceal missing or numerical evidence.
    """
    reason = getattr(native, "physical_failure_reason", None)
    native_failure_error = bool(error and (error.split(":", 1)[0] == "PhysicalTaskFailure"
        or error.startswith("ScriptError: ") and error.endswith(
            "PHYSICS_INVALID: Native finite physical task failure: " + str(reason))))
    # ScriptRuntime wraps the trusted native safety exception. The message
    # alone cannot establish a fall: native flags, committed motor/state edges
    # and every finite/contact readback below are still mandatory.
    if (not native_failure_error
            or reason not in {"tilt", "base_height"} or not getattr(native, "_valid", False)
            or not trace.complete() or set(verdict.get("invalid_reasons", [])) - {"invalid_robot_physics", "controller_instability"}):
        return verdict, False

    def finite(value):
        if isinstance(value, dict):
            return all(finite(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(item) for item in value)
        return not isinstance(value, float) or math.isfinite(value)

    for observation in trace.observations:
        state = observation.get("world_fact", {}).get("physics", {})
        if (not finite(state) or state.get("physics_valid") is not True
                or len(state.get("qpos", [])) < 8 or len(state.get("qvel", [])) < 7
                or not isinstance(state.get("objects"), dict)
                or state.get("robot_environment_contacts", {}).get("valid") is not True
                or any(body.get("contacts_valid") is not True for body in state["objects"].values())):
            return verdict, False
    result = deepcopy(verdict)
    result.update(valid_for_success_rate=True, success=False, classification="native_failure",
                  terminal_reason="robot_fall", termination_reason="physical_failure:" + reason,
                  episode_complete=True, invalid_reasons=[])
    result["physical_failure_classification"] = {"version": "eal_native_physical_failure_v1",
        "basis": "finite native safety stop with complete motor/state/contact evidence",
        "native_reason": reason, "original_verdict": deepcopy(verdict), "thresholds_modified": False}
    return result, True


class NativeSortingTrace:
    """Canonical observations/actions created synchronously from live hook events."""

    native_owned_record_protocol = "detached_native_json_v1"

    class _FrozenDict(dict):
        """Internal JSON tree; public deep copies remain ordinary mutable dicts."""
        def _deny(self, *args, **kwargs):
            raise TypeError("retained native world facts are immutable; deepcopy before editing")
        __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _deny

        def __deepcopy__(self, memo):
            return NativeSortingTrace._detach(self, memo)

    class _FrozenList(list):
        def _deny(self, *args, **kwargs):
            raise TypeError("retained native world facts are immutable; deepcopy before editing")
        __setitem__ = __delitem__ = append = extend = insert = pop = remove = clear = reverse = sort = __iadd__ = __imul__ = _deny

        def __deepcopy__(self, memo):
            return NativeSortingTrace._detach(self, memo)

    @staticmethod
    def _detach(value, memo=None):
        """Detach native JSON trees without calling deepcopy for every scalar.

        The SDK boundary contains large lists of builtin numbers and strings.
        Those immutable values can be shared exactly, including signed zero and
        integer/float distinctions. Preserve deepcopy's memo and fallback for
        aliases, cycles, subclasses and any non-JSON extension object. Frozen
        internal containers still become ordinary mutable public containers.
        """
        kind = type(value)
        if kind in _TRACE_ATOMS:
            return value
        if memo is None:
            memo = {}
        identity = id(value)
        if identity in memo:
            return memo[identity]
        if kind is dict or kind is NativeSortingTrace._FrozenDict:
            result = {}
            memo[identity] = result
            memo.setdefault(id(memo), []).append(value)
            for key, item in value.items():
                detached_key = key if type(key) in _TRACE_ATOMS else deepcopy(key, memo)
                result[detached_key] = item if type(item) in _TRACE_ATOMS else NativeSortingTrace._detach(item, memo)
            return result
        if kind is list or kind is NativeSortingTrace._FrozenList:
            result = []
            memo[identity] = result
            memo.setdefault(id(memo), []).append(value)
            for item in value:
                result.append(item if type(item) in _TRACE_ATOMS else NativeSortingTrace._detach(item, memo))
            return result
        return deepcopy(value, memo)

    _MISSING = object()

    def _freeze_state(self, value, previous=_MISSING):
        """Reuse equal immutable subtrees without changing JSON types or bytes.

        Consecutive begin/commit controller state can differ without advancing
        physics. Deduplication therefore compares actual values, never ticks.
        Dict key order, integer/float distinctions and signed zero are retained.
        """
        kind = type(value)
        if kind in _TRACE_ATOMS:
            if kind is type(previous) and value == previous:
                if kind is not float or value != 0. or math.copysign(1., value) == math.copysign(1., previous):
                    return previous
            return value
        if isinstance(value, (self._FrozenDict, self._FrozenList)):
            return value
        if isinstance(value, dict):
            old = previous if isinstance(previous, self._FrozenDict) else None
            same_keys = old is not None and tuple(value) == tuple(old)
            if same_keys:
                result = None
                for key, item in value.items():
                    frozen = self._freeze_state(item, old[key])
                    if frozen is not old[key]:
                        if result is None:
                            result = self._FrozenDict(old)
                        dict.__setitem__(result, key, frozen)
                return old if result is None else result
            return self._FrozenDict((self._key_atoms.setdefault(key, key), self._freeze_state(item))
                                    for key, item in value.items())
        if isinstance(value, list):
            old = previous if isinstance(previous, self._FrozenList) and len(value) == len(previous) else None
            if old is not None:
                result = None
                for index, item in enumerate(value):
                    frozen = self._freeze_state(item, old[index])
                    if frozen is not old[index]:
                        if result is None:
                            result = self._FrozenList(old)
                        list.__setitem__(result, index, frozen)
                return old if result is None else result
            return self._FrozenList(self._freeze_state(item) for item in value)
        if type(value) is type(previous) and value == previous:
            if not isinstance(value, float) or value != 0. or math.copysign(1., value) == math.copysign(1., previous):
                return previous
        return value

    def __init__(self, attempt_id, *, branch_epoch=0, evaluator=None, journal=None,
                 sorting_history="legacy_json_v1"):
        self.attempt_id, self.branch_epoch = str(attempt_id), int(branch_epoch)
        self.evaluator, self.journal = evaluator, journal
        self.actions, self.observations, self.events = [], [], []
        self.pending = None
        self.origin_tick = None
        self.uncertain_tail = []
        self.device_event_ids = set()
        self.raw_edges = []
        self.media = {}
        self.evaluator_inputs = []
        self._key_atoms = {}
        self._budget_declined_tick = None
        self._control_mode = None
        from ..native_history_stream import validate_sorting_history, LEGACY, new_history_rows, new_history_directory
        self.sorting_history = validate_sorting_history(sorting_history)
        self.history_directory = new_history_directory() if self.sorting_history != LEGACY else None
        if self.history_directory is not None:
            self.actions = new_history_rows(self.history_directory/"actions.jsonl", self.sorting_history, owned_rows=True)
            self.observations = new_history_rows(self.history_directory/"observations.jsonl", self.sorting_history, owned_rows=True)
            self.events = new_history_rows(self.history_directory/"events.jsonl", self.sorting_history, owned_rows=True)
            self.raw_edges = new_history_rows(self.history_directory/"native_edges.jsonl", self.sorting_history, owned_rows=True)

    def observe_script_event(self, entry):
        """Record explicit grader inputs at their actual committed edge boundary."""
        self.evaluator_inputs.append({"action_boundary": len(self.actions), "entry": deepcopy(entry)})
        self.evaluator.observe_script_event(deepcopy(entry))

    def _observation(self, state, tick):
        with timing_measure("native.recording.freeze_state", category="native_recording"):
            state = self._freeze_state(state)
        physics = state["physics"]
        local = tick - self.origin_tick
        sample_id = f"{self.attempt_id}:b{self.branch_epoch}:s{local:09d}"
        # Encoders are an actual proprioceptive interface. Geometric simulator
        # state, private object IDs, barcode mappings and maps stay in world_fact.
        observable = {"joint_positions": self._detach(physics["qpos"][7:]),
                      "joint_velocities": self._detach(physics["qvel"][6:])}
        value = ObservationSample(sample_id, self.attempt_id, self.branch_epoch,
            local, tick, float(physics["time"]), state, observable,
            availability={"world_fact": True, "robot_observable": True,
                          "ego_image": False, "ego_depth": False}).to_dict()
        # This private immutable tree is shared with the raw apply sidecar.
        # Backend result deepcopy detaches it into mutable standard containers.
        value["world_fact"] = state
        if tick in self.media:
            self._bind_media(value, self.media[tick])
        self.observations.append(value)
        if self.evaluator is not None:
            with timing_measure("native.recording.evaluator_detach", category="native_recording"):
                detached = self._detach(physics)
            with timing_measure("native.evaluator.observe", category="native_evaluation") as measured:
                self.evaluator.observe(detached)
                measured["metrics"]["observations_evaluated"] = 1
        return value

    @staticmethod
    def _bind_media(observation, media):
        observation["robot_observable"].update(deepcopy(media))
        observation["availability"].update(ego_image=True, ego_depth=True)

    def bind_media(self, tick, media):
        if self.history_directory is not None:
            self.media.clear()
        self.media[tick] = deepcopy(media)
        for observation in self.observations[-1:]:
            if observation["physics_tick"] == tick:
                self._bind_media(observation, media)

    @timing_measure("native.recording.trace", category="native_recording")
    def __call__(self, incoming):
        return self._consume_native_record(incoming, owned=False)

    @timing_measure("native.recording.trace", category="native_recording")
    def accept_owned_native_record(self, incoming):
        """Accept a fresh validated builtin JSON tree from the typed native sink."""
        return self._consume_native_record(incoming, owned=True)

    def _consume_native_record(self, incoming, *, owned):
        with timing_measure("native.recording.trace_detach", category="native_recording"):
            row = incoming if owned else self._detach(incoming)
        if self.journal is not None:
            consumer = getattr(self.journal, 'consume_readonly', None)
            if (getattr(self.journal, 'native_record_consumer_protocol', None) == 'read_only_native_json_v1'
                    and callable(consumer)):
                # Freeze the privately owned boundary before compact encoding.
                # Static subtrees then share identity with the preceding state;
                # journaling still precedes budget/phase checks as before.
                with timing_measure('native.recording.freeze_state', category='native_recording'):
                    if row.get('phase') == 'begin' and isinstance(row.get('pre'), dict):
                        previous = self.observations[-1]['world_fact'] if self.observations else self._MISSING
                        row['pre'] = self._freeze_state(row['pre'], previous)
                    elif (row.get('phase') == 'commit' and self.pending is not None
                          and isinstance(row.get('post'), dict)):
                        row['post'] = self._freeze_state(row['post'], self.pending['begin']['pre'])
                consumer(row)
            else:
                with timing_measure("native.recording.journal_detach", category="native_recording"):
                    journal_row = self._detach(row)
                self.journal(journal_row)
        phase, tick = row["phase"], row["physics_tick"]
        if phase == "begin":
            from ..sorting_actuators import control_mode, validate_drive_begin, DRIVES
            if "requested" in row:
                mode = control_mode(row)
                if self._control_mode is not None and mode != self._control_mode:
                    raise AdapterError("Native actuator mode changed within a sorting trace")
                if mode == DRIVES:
                    validate_drive_begin(row)
                self._control_mode = mode
            if getattr(self, "budget_guard", None) is not None:
                from ..native_budget import NativeBudgetExceeded
                try:
                    self.budget_guard.before_command(1)
                except NativeBudgetExceeded:
                    self._budget_declined_tick = tick
                    raise
            if self.pending is not None or self.uncertain_tail:
                raise AdapterError("Native edge began after an incomplete edge")
            if self.origin_tick is None:
                self.origin_tick = tick
                with timing_measure("native.recording.freeze_state", category="native_recording"):
                    row["pre"] = self._freeze_state(row["pre"])
                self._observation(row["pre"], tick)
            elif tick != self.observations[-1]["physics_tick"]:
                raise AdapterError("Native action stream has an unrecorded physics interval")
            else:
                with timing_measure("native.recording.freeze_state", category="native_recording"):
                    row["pre"] = self._freeze_state(row["pre"], self.observations[-1]["world_fact"])
            self.pending = {"begin": row}
        elif (phase == "failed" and self.pending is None and row.get("applied") is False
                and self._budget_declined_tick == tick):
            # The native submitter reports the refused begin before re-raising
            # its original budget exception. No motor submit or step occurred.
            self._budget_declined_tick = None
            return
        elif self.pending is None or self.pending["begin"]["physics_tick"] != tick:
            raise AdapterError("Native edge phase does not match its begin")
        elif phase == "applied":
            if "applied" in self.pending:
                raise AdapterError("Duplicate native apply")
            from ..sorting_actuators import control_mode, validate_drive_applied, DRIVES
            if control_mode(self.pending["begin"]) == DRIVES:
                validate_drive_applied(self.pending["begin"], row)
            self.pending["applied"] = row
        elif phase == "failed":
            self.uncertain_tail.append({**self.pending, "failure": row})
            self.pending = None
        elif phase == "commit":
            if getattr(self, "budget_guard", None) is not None:
                self.budget_guard.after_command(1)
            if "applied" not in self.pending or row["physics_tick_end"] != tick + 1:
                raise AdapterError("Native post state lacks a successful one-tick apply")
            begin, applied = self.pending["begin"], self.pending["applied"]
            pre = self.observations[-1]
            with timing_measure("native.recording.freeze_state", category="native_recording"):
                row["post"] = self._freeze_state(row["post"], begin["pre"])
            post = self._observation(row["post"], tick + 1)
            event_ids = self._device_events(row["post"]["physics"], tick)
            edge = NativeAction(len(self.actions), self.attempt_id, self.branch_epoch,
                tick - self.origin_tick, tick, pre["sample_id"], post["sample_id"],
                begin["requested"], begin["clipped"], applied["applied"], hold_ticks=1,
                source=begin["source"], event_ids=tuple(event_ids)).to_dict()
            self.actions.append(edge)
            # Internal controller computations between adjacent motor submits
            # belong to the replay sidecar rather than actor observations.
            self.raw_edges.append({**self.pending, "commit": row})
            self.pending = None
        else:
            raise AdapterError(f"Unsupported native edge phase {phase}")

    def _device_events(self, physics, tick):
        created = []
        for event in physics.get("logistics_cycle", {}).get("events", []):
            identity = sha256(event)
            if identity in self.device_event_ids:
                continue
            self.device_event_ids.add(identity)
            event_id = f"{self.attempt_id}:device:{len(self.events):09d}"
            self.events.append(EventRecord(event_id=event_id, attempt_id=self.attempt_id,
                kind=str(event["event"]), branch_epoch=self.branch_epoch,
                start_tick=tick - self.origin_tick, end_tick=tick - self.origin_tick + 1,
                stage="sorting_device", entities=(event["parcel"],) if event.get("parcel") else (),
                detector_version="native_logistics_cycle", source="online",
                observability="privileged", payload=deepcopy(event)).to_dict())
            created.append(event_id)
        return created

    def complete(self):
        return self.pending is None and not self.uncertain_tail and bool(self.actions)


class IsaacSortingBackend:
    def __init__(self, native_backend, *, task_id="physical_sorting_v1", target=None,
                 scene_manifest=None, validator_cold_start=None):
        required = ("set_native_edge_sink", "_submit_native_tick", "evaluation_state",
                    "replay_native_effort", "advance", "reset")
        if any(not callable(getattr(native_backend, name, None)) for name in required):
            raise AdapterError("Sorting adapter requires the actual native apply/step hooks")
        if task_id not in {"physical_sorting_v1", "physical_sorting_single_v1",
                           "physical_sorting_v2", "physical_sorting_single_v2"}:
            raise ValueError("Unknown sorting task contract")
        if ("single" in task_id) != (target is not None):
            raise ValueError("Single-parcel task requires an explicit target; batch task forbids it")
        self.native, self.task_id, self.target = native_backend, task_id, target
        self.scene_manifest = deepcopy(scene_manifest)
        declared_embodiment = (self.scene_manifest or {}).get("embodiment", {}).get("id")
        native_manifest = getattr(self.native, "manifest", {}) or {}
        native_embodiment = native_manifest.get("robot", {}).get("embodiment")
        if (declared_embodiment is not None and native_embodiment is not None
                and str(declared_embodiment) != str(native_embodiment)):
            # Do not let a sorting scene silently run with the other robot's
            # controller/contact contract. G1 legacy manifests may omit the
            # field, so the check remains conservative for those packages.
            raise AdapterError(
                "Sorting scene robot differs from native backend robot: "
                f"{declared_embodiment!r} != {native_embodiment!r}")
        if validator_cold_start is not None and not callable(validator_cold_start):
            raise TypeError("validator_cold_start must be a trusted execution-service callback")
        self._validator_cold_start = validator_cold_start
        self.episode = None
        self._used_world = False
        self.result = None
        from ..native_frame_spool import new_frame_store
        self.frames, self.depth_frames = new_frame_store("sorting_rgb"), new_frame_store("sorting_depth")
        self.deliveries = []
        self.semantic_frames, self.evaluator_visibility = new_frame_store("sorting_semantic"), []
        self.stage_hash = hashlib.sha256(Path(self.native.stage_file).read_bytes()).hexdigest()

    def hello(self):
        from ..sorting_actuators import DRIVES, EFFORT
        drives = getattr(getattr(self.native, "controller", None), "control_mode", EFFORT) == DRIVES
        return {"backend": "isaac_logistics", "status": "available",
            "native_validation": "native_validation_pending", "determinism_tier": "unknown",
            "native_action_apply_hook": "per_physics_tick", "replay_prefix": "controller_input_journal_with_per_edge_validation",
            "branch_suffix": "unsupported_for_implicit_drive_controller" if drives else "explicit_joint_efforts_only",
            "native_control_mode": DRIVES if drives else EFFORT,
            "stage_sha256": self.stage_hash,
            "limitations": ["full native witness not certified",
                "legacy effort-only sources cannot reconstruct AMO or branch",
                "policy/high-level continuation and RGB-D equivalence are not certified",
                "reference executor sensor delivery is not inferred from recorded frames"]}

    def start_episode(self, spec):
        if self._used_world:
            self.native.set_native_edge_sink(None)
            self.native.reset()
        self.episode = deepcopy(spec)
        self._used_world = True
        self.result = None
        from ..native_frame_spool import new_frame_store
        self.frames, self.depth_frames = new_frame_store("sorting_rgb"), new_frame_store("sorting_depth")
        self.deliveries = []
        self.semantic_frames, self.evaluator_visibility = new_frame_store("sorting_semantic"), []
        initial = self.native.evaluation_state()
        self.initial_state = deepcopy(initial)
        return {"status": "available", "initial_state_digest": sha256(initial),
            "stage_sha256": self.stage_hash, "task_id": self.task_id,
            "initialization": deepcopy(self.native._startup_settle_evidence)}

    def _verify_reconstructed_cold_start(self):
        guard = getattr(self, "_validator_cold_start", None)
        if not callable(guard):
            raise AdapterError("Native reconstruction requires a trusted post-cold-start guard")
        report = guard(self.native, deepcopy(self.initial_state))
        if not isinstance(report, dict) or report.get("status") != "passed":
            raise AdapterError("Reconstructed cold world failed native physics/settings validation")
        self._reconstructed_cold_start = deepcopy(report)
        return report

    def _evaluator(self):
        from logistics_benchmark.evaluator import SortingEvaluator
        path = Path(self.native.scene) / "task_scene.json"
        scene_config = json.loads(path.read_text()) if path.is_file() else deepcopy(self.native.manifest)
        scene_config["support_surfaces"] = deepcopy(self.native.manifest.get("support_surfaces", {}))
        evaluator = SortingEvaluator(self.native.manifest["objects"], target=self.target,
            task=self.task_id, profile=self.native.judgement_profile,
            scene_config=scene_config)
        evaluator.v3.contacts.require_native_timing = bool((getattr(self, "episode", None) or {}).get("effective_budget"))
        return evaluator

    def _command(self, command):
        allowed = {"seconds", "base_velocity", "arm_targets", "hand_targets", "joint_positions", "joint_velocities", "joint_efforts"}
        if not isinstance(command, dict) or set(command) - allowed or "seconds" not in command:
            raise ValueError("Sorting actions require seconds and explicit motor commands")
        if "joint_efforts" in command and set(command) - {"joint_efforts", "seconds"}:
            raise ValueError("Direct efforts cannot mix with AMO targets")
        if 'joint_velocities' in command and 'base_velocity' in command:
            raise ValueError('Named wheel velocities cannot mix with a base velocity reference')
        epoch = self.native.epoch
        # Validate duration before submitting commands. Backend gates validate
        # actuator dimensions, motor ceilings, epoch and native physical health.
        seconds = self.native.limits.duration(command["seconds"])
        if "joint_efforts" in command:
            self.native.joint_efforts(epoch, command["joint_efforts"])
        if "base_velocity" in command:
            self.native.base_velocity(epoch, *command["base_velocity"])
        if 'joint_velocities' in command:
            self.native.joint_velocity_targets(epoch, command['joint_velocities'])
        if "joint_positions" in command:
            self.native.joint_position_targets(epoch, command["joint_positions"])
        for side, values in command.get("arm_targets", {}).items():
            self.native.arm_target(epoch, side, values)
        for side, values in command.get("hand_targets", {}).items():
            self.native.hand_joint_target(epoch, side, values)
        self.native.advance(epoch, seconds)

    def run_attempt(self, request):
        if self.episode is None:
            raise AdapterError("start_episode must succeed before a sorting attempt")
        if self.result is not None:
            raise AdapterError("A new attempt requires explicit prefix reconstruction, not implicit reset")
        reference = request.get("reference_executor")
        actions = request.get("actions")
        policy = request.get("policy")
        data_engine = request.get("data_engine_executor")
        from ..information_access import resolve_request_profile
        profile = resolve_request_profile(request)
        if data_engine is not None and (profile != "offline_data_engine" or not callable(data_engine)):
            raise ValueError("data_engine_executor requires the offline Data Engine profile")
        if sum(value is not None for value in (reference, actions, policy, data_engine)) != 1:
            raise ValueError("Supply explicit actions, policy, offline Data Engine program or reference executor")
        if policy is not None and (not callable(policy) or not self.native.render):
            raise ValueError("Policy callback requires native RGB-D rendering")
        if reference is not None and (not callable(reference) or not request.get("privileged_inputs_used")):
            raise ValueError("Reference witness must declare privileged inputs")
        from ..native_budget import freeze_budget, native_action_limit, NativeBudgetGuard, activate_native_budget_guard
        budget = freeze_budget(request, self.episode)
        if budget is not None and actions:
            ticks = sum(round(float(row["seconds"]) / self.native.settings.physics.timestep) for row in actions)
            if ticks > min(budget["native_commands"], budget["physics_ticks"]):
                raise AdapterError("precomputed sorting program cannot fit the frozen native budget")
        work_order = request.get("work_order", self.episode.get("work_order", {}))
        if work_order:
            targets = work_order.get("targets", [])
            ids = [row["entity_id"] for row in targets]
            if len(set(ids)) != len(ids) or work_order.get("target_count", len(ids)) != len(ids):
                raise AdapterError("sorting work order contains duplicate targets or inconsistent count")
            if not ids or not set(ids) <= set(self.native.manifest["objects"]):
                raise AdapterError("sorting work order contains missing physical targets")
            if len(ids) == 1:
                self.target = ids[0]
                self.task_id = "physical_sorting_single_v2"
            elif set(ids) != set(self.native.manifest["objects"]):
                raise AdapterError("long sorting work order must contain all supply parcels")
        trace = NativeSortingTrace(request["attempt_id"], branch_epoch=request.get("branch_epoch", 0),
            evaluator=self._evaluator(), journal=request.get("journal"), sorting_history=request.get("sorting_history", "legacy_json_v1"))
        self._stream_auxiliary_history(trace)
        trace.budget_guard = NativeBudgetGuard(budget) if budget else None
        if trace.budget_guard is not None:
            from ..information_access import information_contract
            trace.budget_guard.agent_profile = information_contract(profile)["agent_profile"]
        self.budget_guard = trace.budget_guard
        policy_origin = self.native.time
        self.native.set_native_edge_sink(trace)
        error, terminal_exception = None, None
        budget_context = activate_native_budget_guard(trace.budget_guard)
        budget_context.__enter__()
        try:
            if reference is not None:
                reference(self.native)
            elif data_engine is not None:
                try:
                    data_engine(self)
                except Exception as exc:
                    metadata = request.get("data_engine_program_metadata") or {}
                    if metadata.get("program_error") and not metadata.get("infrastructure_error"):
                        from ..policy_rejection import NativePolicyRejected
                        trace.policy_failure = NativePolicyRejected(str(exc), kind="policy_program_error", stage="generated_program").record(
                            tick=round(self.native.time/self.native.settings.physics.timestep), action_index=len(trace.actions), attributable_to_agent=True)
                    raise
            elif policy is not None:
                from ..policy_feedback import LivePolicyFeedback
                live_feedback = LivePolicyFeedback()
                maximum = native_action_limit(request, self.episode)
                for _ in range(maximum):
                    sensor = self._capture_media(trace, delivered=True)
                    # All arrays and dictionaries below are detached from the
                    # retained media, trace and simulator-owned sensor buffers.
                    observation = self.data_engine_observation(sensor) if profile == "offline_data_engine" else sensor
                    from ..policy_rejection import NativePolicyRejected
                    from logistics_benchmark.runtime.primitives.actions import ActionRejected, PhysicsInvalid
                    try:
                        command = policy(deepcopy(observation))
                    except (ValueError, TypeError, KeyError, IndexError, SyntaxError, NameError, AttributeError, ArithmeticError) as exc:
                        boundary_error = any(str(exc).startswith(prefix) for prefix in (
                            "privileged field leaked", "offline Data Engine requires separate",
                            "policy actor observation must", "public task must"))
                        if not boundary_error and live_feedback.rejected(policy, exc, None,
                                task="logistics_sorting",
                                tick=round(self.native.time/self.native.settings.physics.timestep),
                                action_index=len(trace.actions),
                                physics_unchanged=float(sensor["sim_time"]) == float(self.native.time)):
                            continue
                        kind = "invalid_policy_action" if "invalid_policy_action:" in str(exc) else "policy_program_error"
                        trace.policy_failure = NativePolicyRejected(str(exc), kind=kind, stage="callback").record(
                            tick=round(self.native.time/self.native.settings.physics.timestep), action_index=len(trace.actions), attributable_to_agent=True)
                        raise
                    if command is None:
                        break
                    command_origin = self.native.time
                    try:
                        self._command(deepcopy(command))
                    except (ValueError, TypeError, ActionRejected) as exc:
                        if isinstance(exc, PhysicsInvalid):
                            raise
                        if live_feedback.rejected(policy, exc, command, task="logistics_sorting",
                                tick=round(self.native.time/self.native.settings.physics.timestep),
                                action_index=len(trace.actions),
                                physics_unchanged=self.native.time == command_origin):
                            continue
                        trace.policy_failure = NativePolicyRejected(str(exc)).record(
                            tick=round(self.native.time/self.native.settings.physics.timestep), action_index=len(trace.actions), attributable_to_agent=True)
                        raise
            else:
                if self.native.render:
                    self._capture_media(trace, delivered=False)
                for command in actions:
                    self._command(deepcopy(command))
                    if self.native.render:
                        self._capture_media(trace, delivered=False)
        except BaseException as exc:
            terminal_exception = exc
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                self._finalize_terminal_stop(trace, terminal_exception, request)
            except Exception as exc:
                # Keep the original policy error in the independent receipt;
                # a failed physical finalization is infrastructure evidence.
                error = f"AdapterError: terminal stop finalization failed: {type(exc).__name__}: {exc}"
            finally:
                budget_context.__exit__(None, None, None)
                self.native.set_native_edge_sink(None)
        if not trace.actions and trace.pending is None and not trace.uncertain_tail:
            # A measured zero-action attempt has one real initial boundary, not
            # a fabricated motor edge. Reject any hidden physical advancement.
            trace.zero_action_clock_valid = math.isclose(self.native.time, policy_origin, rel_tol=0., abs_tol=1e-12)
            if trace.origin_tick is None:
                tick = round(self.native.time/self.native.settings.physics.timestep)
                trace.origin_tick = tick
                trace._observation(self.native._native_boundary_state(), tick)
        return self._result(trace, error, request)

    def _finalize_terminal_stop(self, trace, failure, request):
        """Commit one accepted stop through the existing live control boundary.

        This is bounded harness finalization, never a policy retry or recovery.
        Unknown tails, incomplete edges and zero-action rejections remain as-is.
        """
        from ..native_budget import ACTIVE_NATIVE_BUDGET_GUARD, is_budget_termination
        native = self.native
        tail = getattr(native, "_native_pending_commands", [])
        receipt = {"schema": "fede.sorting.terminal_stop_finalization.v1",
                   "source": "authoritative_run_attempt_finalization", "status": "not_needed",
                   "original_error": None if failure is None else f"{type(failure).__name__}: {failure}",
                   "task_program_retry": False, "new_stop_issued": False,
                   "actions_before": len(trace.actions), "time_before": native.time}
        trace.terminal_stop_finalization = receipt
        if not (callable(request.get("data_engine_executor"))
                and request.get("agent_profile") == "offline_data_engine"
                and all(request.get(name) is None for name in ("reference_executor", "policy", "actions"))):
            receipt.update(status="not_applicable", reason="outside_explicit_offline_data_engine_path")
            return
        if not tail:
            return

        def refuse(reason):
            receipt.update(status="refused", reason=reason)

        from logistics_benchmark.scripted import ScriptError
        metadata = request.get("data_engine_program_metadata") or {}
        if isinstance(failure, (KeyboardInterrupt, SystemExit)):
            return refuse("external_interruption")
        if failure is not None and is_budget_termination(failure):
            return refuse("budget_termination")
        if metadata.get("infrastructure_error") or (failure is not None and not isinstance(failure, ScriptError)):
            return refuse("unknown_or_infrastructure_exception")
        if not trace.actions:
            return refuse("zero_action_attempt")
        if not trace.complete() or getattr(native, "_native_edge_active", False):
            return refuse("incomplete_native_edge")
        if not isinstance(tail, list) or len(tail) != 1 or not isinstance(tail[0], dict):
            return refuse("unsupported_command_tail")
        command = tail[0]
        provenance = command.get("provenance")
        if (set(command) != {"method", "arguments", "provenance"} or command.get("method") != "stop"
                or command.get("arguments") != [] or not isinstance(provenance, dict)
                or set(provenance) != {"active_intent_id", "active_intent_name", "script_recording"}
                or any(value is not None and not isinstance(value, str) for key, value in provenance.items()
                       if key != "script_recording") or type(provenance.get("script_recording")) is not bool):
            return refuse("unsupported_command_tail")
        receipt["accepted_stop"] = deepcopy(command)
        boundary = trace.observations[-1]["world_fact"]
        physics = boundary.get("physics", {})
        def physical_boundary_valid(boundary):
            state = boundary.get("physics", {})
            objects = state.get("objects")
            # Native exit retirement removes active objects from readback.
            # Empty inventory is known only from matching complete native and
            # last-commit retirement provenance, never from the task score.
            inventory_known = isinstance(objects, dict) and bool(objects)
            if isinstance(objects, dict) and not objects:
                expected = native.manifest.get("objects", {})
                recorded = boundary.get("retired_entities")
                live_retired = getattr(native, "_retired", None)
                inventory_known = (isinstance(expected, dict) and bool(expected)
                    and isinstance(recorded, list) and all(isinstance(name, str) for name in recorded)
                    and len(recorded) == len(set(recorded)) and isinstance(live_retired, set)
                    and set(recorded) == live_retired == set(expected))
            return (getattr(native, "_valid", False) is True
                and not getattr(native, "physical_failure_reason", None)
                and not getattr(native, "physics_invalid_reason", None)
                and state.get("physics_valid") is True
                and state.get("robot_environment_contacts", {}).get("valid") is True
                and inventory_known
                and all(body.get("contacts_valid") is True for body in objects.values())
                and getattr(native, "_external_joint_efforts", None) is None)
        if not physical_boundary_valid(boundary):
            return refuse("invalid_or_unsupported_physical_boundary")
        dt, hz = native.settings.physics.timestep, native.settings.physics.control_hz
        tick, quantum = round(native.time / dt), 1. / hz
        ticks = round(quantum / dt)
        if (trace.observations[-1]["physics_tick"] != tick
                or not math.isclose(physics.get("time", math.nan), native.time, abs_tol=1e-8, rel_tol=0.)
                or ticks < 1 or not math.isclose(ticks * dt, quantum, abs_tol=1e-10, rel_tol=0.)):
            return refuse("unmeasured_clock_boundary")
        guard = getattr(trace, "budget_guard", None)
        if (guard is None or ACTIVE_NATIVE_BUDGET_GUARD.get() is not guard or guard.pending_ticks
                or getattr(native, "_native_edge_sink", None) is not trace):
            return refuse("missing_or_unsettled_active_guard")
        receipt.update(status="admitted", control_quantum_s=quantum, physics_ticks=ticks,
                       tick_before=tick, budget_hash=sha256(guard.budget))
        # Check the entire minimum quantum without reserving twice. The
        # original trace still reserves/settles each real physics edge.
        try:
            guard.check_wall()
            guard._check("native_commands", ticks)
            guard._check("physics_ticks", ticks)
        except Exception as exc:
            receipt.update(status="refused", reason="frozen_budget_cannot_fit_control_quantum",
                           error=f"{type(exc).__name__}: {exc}")
            raise
        try:
            native.advance(native.epoch, quantum)
            if (not trace.complete() or len(trace.actions) != receipt["actions_before"] + ticks
                    or trace.observations[-1]["physics_tick"] != tick + ticks
                    or not math.isclose(native.time, receipt["time_before"] + quantum, abs_tol=1e-8, rel_tol=0.)
                    or getattr(native, "_native_pending_commands", []) or guard.pending_ticks
                    or not physical_boundary_valid(trace.observations[-1]["world_fact"])):
                raise AdapterError("terminal stop did not produce a complete measured control quantum")
        except BaseException as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                           actions_after=len(trace.actions), time_after=native.time)
            raise
        receipt.update(status="committed", actions_after=len(trace.actions), time_after=native.time,
                       tick_after=trace.observations[-1]["physics_tick"],
                       measured_final_state_digest=sha256(trace.observations[-1]["world_fact"]))

    def _stream_auxiliary_history(self, trace):
        if trace.history_directory is not None:
            from ..native_history_stream import new_history_rows
            self.deliveries = new_history_rows(trace.history_directory/"deliveries.jsonl", trace.sorting_history)
            self.evaluator_visibility = new_history_rows(trace.history_directory/"visibility.jsonl", trace.sorting_history)

    def data_engine_observation(self, robot_observable):
        """Detached full simulator knowledge; robot observations stay a separate channel."""
        boundary = self.native._native_boundary_state()
        from ..information_access import information_contract
        return {"agent_profile": "offline_data_engine",
            "information_contract": information_contract(),
            "world_fact": deepcopy(boundary),
            "robot_observable": deepcopy(robot_observable),
            "scene": {"manifest": deepcopy(self.scene_manifest),
                      "native_manifest": deepcopy(self.native.manifest)},
            "task": {"task_id": self.task_id, "target": self.target,
                     "judgement": deepcopy(self.native.judgement_profile)},
            "controller_geometry": {"controller_state": deepcopy(boundary.get("controller", {})),
                                    "robot": deepcopy(self.native.manifest.get("robot", {}))}}

    def _public_job_instruction(self):
        task = {"task_id": self.task_id, "operation": "sort_single_parcel" if getattr(self, "target", None) else "clear_supply_trough"}
        if getattr(self, "target", None):
            task["target_id"] = self.target
            barcode = self.native.manifest["objects"][self.target].get("barcode", {})
            if isinstance(barcode, dict) and isinstance(barcode.get("value"), str):
                task["target_barcode"] = barcode["value"]
        return task

    def _capture_media(self, trace, *, delivered):
        from ..sorting_visibility import capture_visibility

        frame = self.native.snapshot()
        if float(frame.time) != float(self.native.time):
            raise AdapterError("Ego evaluator snapshot time differs from actual native capture time")
        tick = round(self.native.time / self.native.settings.physics.timestep)
        stem = f"media/ego_{tick:09d}"
        rgb_ref, depth_ref = stem + ".png", stem + ".npy"
        calibration = {"intrinsics": frame.intrinsics.tolist(),
            "camera_local_to_torso": self.native._camera_local.tolist(),
            "depth_model": "distance_to_image_plane_m",
            "width": int(frame.rgb.shape[1]), "height": int(frame.rgb.shape[0])}
        metadata = {"ego_image": {"ref": rgb_ref}, "ego_depth": {"ref": depth_ref},
                    "camera_calibration": calibration, "job_instruction": self._public_job_instruction()}
        origin = trace.origin_tick if trace.origin_tick is not None else tick
        sample_id = f"{trace.attempt_id}:b{trace.branch_epoch}:s{tick - origin:09d}"
        if tick not in trace.media:
            semantic_ref = f"evaluation/ego_semantic_{tick:09d}.npy"
            evidence = capture_visibility(frame, label_ids=self.native.label_ids,
                parcel_ids=list(self.native.manifest["objects"]), camera_prim=self.native.manifest["robot"]["camera_prim"],
                sample_id=sample_id, physics_tick=tick, calibration=deepcopy(calibration),
                rgb_ref=rgb_ref, depth_ref=depth_ref, semantic_ref=semantic_ref)
            self.frames.append((rgb_ref, frame.rgb.copy()))
            self.depth_frames.append((depth_ref, frame.depth.copy()))
            self.semantic_frames.append((semantic_ref, frame.labels.copy()))
            self.evaluator_visibility.append(evidence)
        trace.bind_media(tick, metadata)
        self.deliveries.append({"sample_id": sample_id, "physics_tick": tick,
            "sim_time": float(frame.time), **deepcopy(metadata),
            "delivered_to_control": bool(delivered),
            "control_mode": "actor_callback" if delivered else "open_loop_actuator_commands"})
        measured = self.native.evaluation_state()
        return {"sample_id": sample_id, "sim_time": float(frame.time), "job_instruction": self._public_job_instruction(),
            **({"joint_names": list(self.native.articulation.dof_names)}
               if getattr(self.native, "articulation", None) is not None else {}),
            "rgb": frame.rgb.copy(), "depth": frame.depth.copy(),
            "camera_calibration": deepcopy(calibration),
            "joint_positions": deepcopy(measured["qpos"][7:]),
            "joint_velocities": deepcopy(measured["qvel"][6:])}

    def _reconstruction_identity(self):
        from dataclasses import asdict

        from ..scenes.contracts import file_sha256

        root = self.native.root
        from ..sorting_actuators import DRIVES, EFFORT, drive_profile
        drives = getattr(self.native.controller, "control_mode", EFFORT) == DRIVES
        paths = [*sorted((root / "src/logistics_benchmark").rglob("*.py"))]
        if not drives:
            paths += [*sorted((root / "vendor/holosoma_inference/g1_control").rglob("*.py")),
                *[root / "assets/models" / name for name in ("amo_jit.pt", "adapter_jit.pt", "adapter_norm_stats.pt", "manifest.json")],
                root / "assets/robot/calibration.json", root / "assets/robot/g1_29dof_with_hand.urdf"]
        files = {str(path.relative_to(root)): file_sha256(path) for path in paths}
        if drives:
            from ..scenes.catalog import ROOT
            robot = ROOT / "assets/robots/pal_tiago_dual"
            profile = drive_profile()
            for path in [robot / "profile.json", ROOT / profile["usd_path"], *sorted((robot / "source").glob("*.xml"))]:
                files["workspace/" + str(path.relative_to(ROOT))] = file_sha256(path)
            files["eal/sorting_actuators.py"] = file_sha256(Path(__file__).parents[1] / "sorting_actuators.py")
        files["eal/isaac_sorting.py"] = file_sha256(__file__)
        files["eal/sorting_replay.py"] = file_sha256(Path(__file__).parents[1] / "sorting_replay.py")
        for name in ("sorting_visibility.py", "native_media.py"):
            files["eal/" + name] = file_sha256(Path(__file__).parents[1] / name)
        return sha256({"files": files, "settings": asdict(self.native.settings),
                       "grader_profile": self.native.judgement_profile})

    @timing_measure("native.finalization.sorting_result", category="native_finalization")
    def _result(self, trace, error, request, *, evaluation_reason=None):
        from ..information_access import information_contract, resolve_request_profile
        from ..validate import check_action_alignment
        access = information_contract(resolve_request_profile(request))
        from ..sorting_actuators import DRIVES, EFFORT, LIMIT_BASIS, drive_profile, validate_drive_result
        mode = getattr(self.native.controller, "control_mode", EFFORT)
        drives = mode == DRIVES
        profile = drive_profile() if drives else None
        contact_protocol = None
        if getattr(self.native, "latest_robot_environment_contacts", {}).get("timing", {}).get("schema") == "logistics.contact_window.v2":
            from logistics_benchmark.judgement.contact_timing import PROTOCOL
            contact_protocol = deepcopy(PROTOCOL)
        if mode not in {DRIVES, EFFORT} or drives and sha256(self.native.controller.profile) != sha256(profile):
            raise AdapterError("Sorting native controller differs from frozen actuator source profile")
        from ..native_budget import is_budget_termination
        budget_exhausted = bool(error and is_budget_termination(error))
        trace.evaluator.finish()
        reason = evaluation_reason if evaluation_reason is not None else "budget_exhausted" if budget_exhausted else "native_error" if error else "actions_complete"
        verdict = trace.evaluator.report(ended=True, reason=reason)
        verdict, physical_failure = classify_native_physical_failure(trace, error, verdict, self.native)
        reference_failure = bool(error and (request.get("reference_executor") is not None
            or request.get("data_engine_executor") is not None) and
            error.split(":", 1)[0] in {"ScriptError", "ScriptBudgetExceeded", "ManipulationGuardError",
                                      "ContactInterrupt", "IKUnreachable"})
        from ..policy_rejection import NativePolicyRejected
        engineering_reference = request.get("reference_executor") is not None
        rejection = getattr(trace, "policy_failure", None)
        finalization = getattr(trace, "terminal_stop_finalization", {})
        evidence_valid = (trace.complete() and finalization.get("status") not in {"refused", "failed"}
                          and (not error or reference_failure or physical_failure or budget_exhausted or rejection is not None))
        status = "valid" if evidence_valid and verdict.get("valid_for_success_rate") else "infra_error"
        generation_failure = None
        if (not trace.actions and len(trace.observations) == 1 and trace.pending is None and not trace.uncertain_tail
                and getattr(trace, "zero_action_clock_valid", False)
                and not getattr(self.native, "_native_pending_commands", [])):
            physical = trace.observations[0]["world_fact"]["physics"]
            known_initial = (physical.get("physics_valid") is True and physical.get("robot_environment_contacts", {}).get("valid") is True
                and isinstance(physical.get("objects"), dict) and bool(physical["objects"])
                and not physical.get("physics_invalid_reason") and not physical.get("physical_failure_reason")
                and all(row.get("contacts_valid") is True for row in physical["objects"].values()))
            known_program_stop = error is None or rejection is not None or budget_exhausted or reference_failure
            if known_initial and known_program_stop:
                status = "invalid_vacuous"
                if not engineering_reference:
                    generation_failure = rejection or NativePolicyRejected(error or "program emitted no native action",
                        kind="budget_exhausted" if budget_exhausted else "policy_program_error" if error else "policy_no_action",
                        stage="before_native_execution").record(tick=trace.observations[0]["physics_tick"], action_index=0, attributable_to_agent=True)
        if status == "infra_error":
            rejection = None
        if evidence_valid:
            check_action_alignment(trace.actions, observations=trace.observations, events=trace.events)
        if trace.history_directory is not None:
            for name in ("actions", "observations", "events", "raw_edges"):
                setattr(trace, name, getattr(trace, name).snapshot())
            self.deliveries = self.deliveries.snapshot()
            self.evaluator_visibility = self.evaluator_visibility.snapshot()
        result = {"attempt_id": trace.attempt_id, "status": status,
            **({"sorting_history": {"schema": history_schema(trace.sorting_history), "profile": trace.sorting_history}}
               if trace.history_directory is not None else {}),
            "execution_role": "engineering_reference" if engineering_reference else "agent",
            "valid_for_metrics": status == "valid" and not engineering_reference and not budget_exhausted,
            "terminated": not budget_exhausted and status == "valid", "truncated": budget_exhausted,
            **({"generation_failure": generation_failure} if generation_failure is not None else {}),
            **({"policy_failure": rejection, "failure_class": rejection["kind"], "terminal_reason": rejection["reason"]}
               if rejection is not None else {}),
            **({"failure_class": "budget_exhausted", "terminal_reason": error} if budget_exhausted else {}),
            **({"native_budget_enforcement": trace.budget_guard.report()} if getattr(trace, "budget_guard", None) else {}),
            **({"terminal_stop_finalization": deepcopy(trace.terminal_stop_finalization)}
               if hasattr(trace, "terminal_stop_finalization") else {}),
            "outcome": "truncated" if budget_exhausted else "first_success" if status == "valid" and verdict["success"] and rejection is None else "complete_fail",
            "task_success": bool(status == "valid" and verdict["success"] and rejection is None),
            "actions": trace.actions, "observations": trace.observations, "events": trace.events,
            "action_digest": action_digest(trace.actions),
            "state_digest": sha256(trace.observations[-1]["world_fact"]) if trace.observations else None,
            "native_edges": trace.raw_edges, "uncertain_tail": trace.uncertain_tail,
            "native_command_tail": deepcopy(getattr(self.native, "_native_pending_commands", [])),
            "native_final_provenance": self.native.native_command_context(),
            "final_boundary_state": deepcopy(self.native._native_boundary_state()),
            "capability": self.hello(), "task_verdict": verdict, "error": error,
            "evaluator_input_journal": {"schema": "fede.eal.sorting_evaluator_inputs.v1",
                "inputs": deepcopy(trace.evaluator_inputs), "termination_reason": reason},
            "initial_state": deepcopy(self.initial_state),
            **({"contact_measurement_protocol": contact_protocol} if contact_protocol is not None else {}),
            "native_execution": {"executed": bool(trace.actions), "state_source": "PhysX tensors",
                "control_source": mode, "task_success": bool(status == "valid" and verdict["success"] and rejection is None),
                "actual_action_frequency_hz": 1. / self.native.settings.physics.timestep},
            **({"native_action_schema": {
                "control_mode": mode, "units": ({"joint_positions": {name: spec["position_unit"] for name, spec in profile["joints"].items()
                    if spec["control"] == "position"}, "joint_velocities": {name: "rad/s" for name, spec in profile["joints"].items()
                    if spec["control"] == "velocity"}} if drives else "N*m"),
                **({"actuator_profile_sha256": sha256(profile), "limit_basis": deepcopy(LIMIT_BASIS)} if drives else {}),
                "coordinate_frame": "joint", "joint_order": list(self.native.articulation.dof_names),
                "applied_field": ["joint_positions", "joint_velocities"] if drives else "joint_efforts", "physics_hz": 1. / self.native.settings.physics.timestep,
                "sampling_policy": "every_native_action_edge", "action_timing": "pre_physics_step"}}
               if getattr(self.native, "articulation", None) is not None else {}),
            "native_episode_context": {"reconstruction_identity": self._reconstruction_identity(),
                **({"embodiment": "pal_tiago_dual", "actuator_profile_sha256": sha256(profile)} if drives else {}),
                "stage_sha256": self.stage_hash,
                "manifest_sha256": sha256(self.native.manifest), "task_id": self.task_id,
                "scene_manifest": deepcopy(self.scene_manifest),
                "initialization": deepcopy(self.native._startup_settle_evidence),
                "physics_timestep_s": self.native.settings.physics.timestep,
                **({"data_engine_execution_identity": deepcopy(request["data_engine_program_metadata"].get("attempt_execution_identity"))}
                   if request.get("data_engine_program_metadata") else {})},
            "privileged_inputs_used": list(request.get("privileged_inputs_used", [])),
            "qualification": "diagnostic", "determinism_tier": "unverified",
            "media_delivery": deepcopy(self.deliveries),
            "evaluator_ego_visibility_schema": "fede.eal.sorting_ego_visibility.v1",
            "evaluator_ego_visibility": deepcopy(self.evaluator_visibility),
            "agent_profile": access["agent_profile"],
            "condition_id": access["condition_id"], "information_contract": access,
            "policy_observation_channels": access["delivered_channels"]
                if (request.get("data_engine_executor") is not None
                    or any(row["delivered_to_control"] for row in self.deliveries)) else [],
            "data_engine_program": deepcopy(request.get("data_engine_program_metadata")),
            "data_engine_context_ref": request.get("data_engine_context_ref"),
            "policy_observation_consumed": request.get("policy") is not None or request.get("data_engine_executor") is not None,
            "policy_observation_sample_ids": [row["sample_id"] for row in self.deliveries
                                               if row["delivered_to_control"]]}
        targets = request.get("work_order", self.episode.get("work_order", {})).get("targets", [])
        per_parcel = verdict.get("per_parcel_v3", verdict.get("per_parcel", {}))
        final_state_id = result["state_digest"]
        result["comparison_targets"] = [{"target_id": row["target_id"], "entity_id": row["entity_id"],
            "success": bool(per_parcel.get(row["entity_id"], {}).get("sorted", False)), "final_state_id": final_state_id}
            for row in targets]
        result["final_state_id"] = final_state_id
        if drives:
            validate_drive_result(result)
        self.result = result
        return deepcopy(result)

    def _legacy_effort_replay(self, request):
        from ..sorting_replay import compare_sorting_initial_state
        from ..validate import check_action_alignment

        source = request["source"]
        from ..sorting_actuators import DRIVES, validate_drive_result
        mode = validate_drive_result(source)
        self._validate_media_binding(source)
        if source.get("uncertain_tail"):
            raise AdapterError("Full replay requires a complete source; use verified committed prefix explicitly")
        if source.get("native_episode_context", {}).get("stage_sha256") != self.stage_hash:
            raise AdapterError("Replay scene differs from source")
        if source.get("action_digest") != action_digest(source["actions"]):
            raise AdapterError("Replay action digest mismatch")
        context = source["native_episode_context"]
        if (context.get("manifest_sha256") != sha256(self.native.manifest)
                or context.get("task_id") != self.task_id
                or context.get("physics_timestep_s") != self.native.settings.physics.timestep):
            raise AdapterError("Replay task/manifest/physics inputs differ from source")
        check_action_alignment(source["actions"], observations=source["observations"],
                               events=source.get("events", []))
        raw = source["native_edges"]
        if len(raw) != len(source["actions"]):
            raise AdapterError("Replay needs every real apply boundary")
        for edge, action in zip(raw, source["actions"]):
            if edge["applied"]["applied"] != action["applied"]:
                raise AdapterError("Source native boundary differs from canonical action")
        self.start_episode(self.episode or request.get("episode", {}))
        self._verify_reconstructed_cold_start()
        initial_comparison = compare_sorting_initial_state(source["initial_state"], self.initial_state)
        trace = NativeSortingTrace(request["attempt_id"], branch_epoch=request.get("branch_epoch", 0),
            evaluator=self._evaluator(), journal=request.get("journal"), sorting_history=request.get("sorting_history", "legacy_json_v1"))
        self._stream_auxiliary_history(trace)
        self.native.set_native_edge_sink(trace)
        error = None
        source_capture_ticks = {row["physics_tick"] for row in source.get("media_delivery", [])}
        try:
            if self.native.render and round(self.native.time / self.native.settings.physics.timestep) in source_capture_ticks:
                self._capture_media(trace, delivered=False)
            if initial_comparison["status"] != "pass":
                raise AdapterError("Cold sorting initial state differs from source")
            for edge, action in zip(raw, source["actions"]):
                if mode == DRIVES:
                    self.native.replay_native_drives(action["applied"], control_boundary=edge["begin"]["control_boundary"],
                        native_readback=edge["applied"]["native_readback"])
                else:
                    self.native.replay_native_effort(action["applied"]["joint_efforts"],
                        control_boundary=edge["begin"]["control_boundary"])
                if self.native.render and round(self.native.time / self.native.settings.physics.timestep) in source_capture_ticks:
                    self._capture_media(trace, delivered=False)
            if self.native.render and not trace.media:
                self._capture_media(trace, delivered=False)
        except Exception as exc:  # noqa: BLE001 -- retain a failed native replay with its committed prefix
            error = f"{type(exc).__name__}: {exc}"
        finally:
            self.native.set_native_edge_sink(None)
        result = self._result(trace, error, request)
        result["replay_validation"] = {"status": "not_certified",
            "reason": "independent per-edge tolerance and controller-prefix certification required",
            "initial_comparison": initial_comparison,
            "source_attempt_id": source["attempt_id"]}
        return result

    def _validate_media_binding(self, source):
        """Bind transport verification to the exact source consumed in memory.

        The worker obtains this receipt independently from the sealed archive.
        A contract-backed replay must never trust unverified frame references.
        """
        from ..native_media import SCHEMA

        receipt = source.get("_native_media_receipt")
        if receipt is None and not self.scene_manifest:
            return  # Legacy in-process mechanical diagnostics have no certificate.
        if (not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA
                or receipt.get("status") != "passed" or receipt.get("task") != "logistics_sorting"):
            raise AdapterError("Sorting reconstruction requires sealed native media verification")
        values = {
            "observations_sha256": source.get("observations"),
            "policy_consumption_sha256": {"consumed": source.get("policy_observation_sample_ids"),
                                          "policy": source.get("policy_observation_consumed")},
            "media_delivery_sha256": source.get("media_delivery"),
        }
        if source.get("evaluator_ego_visibility_schema") is not None or "evaluator_ego_visibility_sha256" in receipt:
            values["evaluator_ego_visibility_sha256"] = {"schema": source.get("evaluator_ego_visibility_schema"),
                                                       "rows": source.get("evaluator_ego_visibility")}
        if any(receipt.get(key) != sha256(value) for key, value in values.items()):
            raise AdapterError("Sorting source media differs from its sealed verification")

    def _validate_reconstruction_source(self, source):
        from ..validate import check_action_alignment

        self._validate_media_binding(source)
        from ..sorting_actuators import EFFORT, validate_drive_result
        if validate_drive_result(source) != getattr(self.native.controller, "control_mode", EFFORT):
            raise AdapterError("Sorting replay actuator control mode differs from source")
        if not isinstance(source, dict) or source.get("action_digest") != action_digest(source["actions"]):
            raise AdapterError("Sorting source action digest differs")
        context = source.get("native_episode_context", {})
        if (context.get("stage_sha256") != self.stage_hash
                or context.get("manifest_sha256") != sha256(self.native.manifest)
                or context.get("task_id") != self.task_id
                or context.get("physics_timestep_s") != self.native.settings.physics.timestep
                or context.get("reconstruction_identity") != self._reconstruction_identity()):
            raise AdapterError("Sorting scene, task, settings or controller implementation differs")
        if source.get("uncertain_tail"):
            raise AdapterError("Select a sealed committed prefix; an uncertain tail cannot be implicitly discarded")
        check_action_alignment(source["actions"], observations=source["observations"], events=source.get("events", []))
        if len(source.get("native_edges", [])) != len(source["actions"]):
            raise AdapterError("Every source action requires a committed native edge")
        for edge, action in zip(source["native_edges"], source["actions"]):
            if (edge["begin"]["requested"] != action["requested"]
                    or edge["begin"]["clipped"] != action["clipped"]
                    or edge["applied"]["applied"] != action["applied"]
                    or edge["begin"]["physics_tick"] != action["physics_tick"]):
                raise AdapterError("Source canonical action differs from its native boundary")

    def replay(self, request):
        source = request["source"]
        if not any((edge.get("begin", {}).get("reconstruction") or {}).get("schema") == "logistics.controller_inputs.v2"
                   for edge in source.get("native_edges", [])):
            if request.get("checkpoint_action_index") is not None:
                raise AdapterError("Legacy effort diagnostics cannot certify a checkpoint")
            return self._legacy_effort_replay(request)
        return self._reconstruct(request, suffix=None)

    def branch(self, request):
        if request.get("policy") is not None or request.get("reference_executor") is not None:
            raise AdapterError("Sorting branches support explicit low-level efforts only")
        source = request.get("source", {})
        from ..sorting_actuators import DRIVES
        if source.get("native_execution", {}).get("control_source") == DRIVES:
            raise AdapterError("TIAGo implicit-drive source does not support an explicit-effort branch suffix")
        if not request.get("attempt_id") or request["attempt_id"] == source.get("attempt_id"):
            raise AdapterError("A branch requires a new child attempt identity")
        suffix = deepcopy(request.get("actions"))
        if not isinstance(suffix, list) or not suffix:
            raise AdapterError("A branch requires nonempty explicit joint-effort actions")
        for command in suffix:
            if (not isinstance(command, dict) or set(command) != {"joint_efforts", "hold_ticks"}
                    or type(command["hold_ticks"]) is not int or not 1 <= command["hold_ticks"] <= 100000):
                raise AdapterError("Branch suffix accepts only joint_efforts and positive physics hold_ticks")
            self.native.limits.numbers(command["joint_efforts"], self.native.articulation.num_dof)
        if type(request.get("checkpoint_action_index")) is not int:
            raise AdapterError("A branch must select an explicit committed action boundary")
        if (request["checkpoint_action_index"] == len(source.get("actions", []))
                and source.get("final_boundary_state", {}).get("physics", {}).get("physical_failure_reason")):
            raise AdapterError("A terminal native safety stop cannot resume control; branch at an earlier committed boundary")
        return self._reconstruct(request, suffix=suffix)

    def _reconstruct(self, request, *, suffix):
        from ..sorting_replay import (
            compare_sorting_initial_state,
            compare_sorting_native_edge,
            controller_reconstruction_plan,
        )

        source = request["source"]
        self._validate_reconstruction_source(source)
        boundary = request.get("checkpoint_action_index")
        boundary = len(source["actions"]) if boundary is None else boundary
        replay_count = len(source["actions"]) if suffix is None else boundary
        if type(boundary) is not int or not 0 <= boundary <= len(source["actions"]):
            raise AdapterError("Checkpoint is outside the committed action stream")
        plan = controller_reconstruction_plan(source["native_edges"], prefix_count=replay_count)
        self.start_episode(deepcopy(self.episode or request.get("episode", {})))
        self._verify_reconstructed_cold_start()
        initial = compare_sorting_initial_state(source["initial_state"], self.initial_state)
        trace = NativeSortingTrace(request["attempt_id"],
            branch_epoch=int(source["observations"][0]["branch_epoch"]) + (1 if suffix is not None else 0),
            evaluator=self._evaluator(), journal=request.get("journal"), sorting_history=request.get("sorting_history", "legacy_json_v1"))
        self._stream_auxiliary_history(trace)
        reports, error, verified, final_comparison = [], None, False, None
        if trace.history_directory is not None:
            from ..native_history_stream import new_history_rows
            reports = new_history_rows(trace.history_directory/"replay_edge_comparisons.jsonl", trace.sorting_history)
        reproduced_physical_failure = False
        checking_prefix, checkpoint_verified = True, False
        checkpoint_state_digest = None
        source_capture_ticks = {row["physics_tick"] for row in source.get("media_delivery", [])}
        evaluator_journal = source.get("evaluator_input_journal")
        evaluator_inputs = []
        if evaluator_journal is not None:
            from ..sorting_replay import validate_evaluator_journal
            validate_evaluator_journal(evaluator_journal, len(source["actions"]))
            evaluator_inputs = deepcopy(evaluator_journal["inputs"])
        evaluator_cursor = 0

        def replay_evaluator_inputs():
            nonlocal evaluator_cursor
            while (evaluator_cursor < len(evaluator_inputs)
                   and evaluator_inputs[evaluator_cursor]["action_boundary"] == len(trace.actions)):
                trace.observe_script_event(evaluator_inputs[evaluator_cursor]["entry"])
                evaluator_cursor += 1

        def observe(row):
            nonlocal checkpoint_verified, checkpoint_state_digest
            if checking_prefix and row["phase"] == "begin":
                replay_evaluator_inputs()
            trace(row)
            if (checking_prefix and row["phase"] == "commit" and self.native.render
                    and row["physics_tick_end"] in source_capture_ticks):
                self._capture_media(trace, delivered=False)
            if checking_prefix and row["phase"] == "commit":
                index = len(trace.raw_edges)-1
                if index >= replay_count:
                    raise AdapterError("Controller reconstruction advanced beyond the selected source stream")
                comparison = compare_sorting_native_edge(source["native_edges"][index], trace.raw_edges[index])
                reports.append({"action_index": index, **comparison})
                if comparison["status"] != "pass":
                    raise AdapterError("Sorting reconstruction diverged at native edge " + str(index))
                if index + 1 == boundary:
                    checkpoint_verified = True
                    checkpoint_state_digest = sha256(row["post"])

        self.native.set_native_edge_sink(observe)
        try:
            if initial["status"] != "pass":
                raise AdapterError("Cold sorting initial state differs from source")
            if self.native.render and round(self.native.time / self.native.settings.physics.timestep) in source_capture_ticks:
                self._capture_media(trace, delivered=False)
            if boundary == 0:
                checkpoint_verified = True
                checkpoint_state_digest = sha256(self.initial_state)
            for unit in plan:
                try:
                    if unit["mode"] == "control_cycle":
                        self.native.replay_native_control_cycle(unit["commands"],
                            velocity_timeout_checked=unit["velocity_timeout_checked"], physics_ticks=unit["physics_ticks"],
                            provenance=unit["provenance"])
                    else:
                        self.native.replay_direct_effort_tick(unit["commands"], control_boundary=unit["control_boundary"],
                            provenance=unit["provenance"])
                except Exception as exc:
                    from logistics_benchmark.runtime.backends.isaac import PhysicalTaskFailure
                    expected_reason = source.get("final_boundary_state", {}).get("physics", {}).get("physical_failure_reason")
                    if not (suffix is None and isinstance(exc, PhysicalTaskFailure) and source.get("status") == "valid"
                            and str(source.get("error", "")).startswith("PhysicalTaskFailure:")
                            and expected_reason == getattr(self.native, "physical_failure_reason", None)
                            and expected_reason in {"tilt", "base_height"}
                            and unit["stop"] == replay_count == len(source["actions"]) == len(reports)):
                        raise
                    reproduced_physical_failure = True
                    error = f"{type(exc).__name__}: {exc}"
            if len(reports) != replay_count or any(row["status"] != "pass" for row in reports):
                raise AdapterError("Sorting prefix did not produce every requested committed edge")
            checking_prefix = False
            replay_evaluator_inputs()
            if suffix is not None:
                # Query the reconstructed live history before accepting child
                # controls. The source's later end reason does not end an earlier
                # prefix, and valid_for_success_rate is false while running.
                prefix_verdict = trace.evaluator.report(ended=False, reason=None)
                prefix_terminal = prefix_verdict.get("terminal_reason")
                prefix_invalid = (prefix_verdict.get("invalid_reasons")
                                  or prefix_verdict.get("classification") == "infrastructure_incomplete")
            # Restore the complete evaluator prefix before claiming verification;
            # annotation/report errors must retain an unverified prefix.
            verified = True
            if suffix is not None and (prefix_terminal or prefix_invalid):
                raise AdapterError("Cannot branch from a terminal or invalid reconstructed sorting prefix")
            if suffix is None:
                # Accepted commands after the last physics edge are explicit
                # terminal controller inputs, not a hidden snapshot restore.
                self.native.replay_native_commands(source.get("native_command_tail", []))
                self.native.replay_native_command_context(source.get("native_final_provenance"))
                final_comparison = compare_sorting_initial_state(source.get("final_boundary_state"), self.native._native_boundary_state())
                if final_comparison["status"] != "pass":
                    raise AdapterError("Final controller/device state differs after recorded command tail")
            if suffix is not None:
                self.native.replay_native_command_context({"active_intent_name": "eal_low_level_branch",
                    "active_intent_id": request["attempt_id"], "script_recording": False})
                substeps = round(1 / (self.native.settings.physics.control_hz * self.native.settings.physics.timestep))
                origin = source["actions"][0]["physics_tick"] if source["actions"] else round(self.native.time / self.native.settings.physics.timestep)
                for command in suffix:
                    for tick in range(command["hold_ticks"]):
                        # Preserve device/control schedule across partial-cycle cut points.
                        absolute = round(self.native.time / self.native.settings.physics.timestep)
                        boundary_tick = (absolute-origin+1) % substeps == 0
                        inputs = [{"method": "joint_efforts", "arguments": [command["joint_efforts"]],
                                   "provenance": self.native.native_command_context()}] if tick == 0 else []
                        self.native.replay_direct_effort_tick(inputs, control_boundary=boundary_tick)
            if self.native.render and (suffix is not None or not trace.media):
                tick = round(self.native.time / self.native.settings.physics.timestep)
                if tick not in trace.media:
                    self._capture_media(trace, delivered=False)
        except Exception as exc:  # noqa: BLE001 -- failed native reconstruction retains committed evidence
            error = f"{type(exc).__name__}: {exc}"
        finally:
            self.native.set_native_edge_sink(None)
        result = self._result(trace, error, request, evaluation_reason=(
            evaluator_journal["termination_reason"] if suffix is None and verified and evaluator_journal else None))
        if trace.history_directory is not None:
            reports = reports.snapshot()
        result["replay_validation"] = {"schema": "fede.eal.sorting_prefix_reconstruction.v1",
            "status": "pass" if verified and (suffix is not None or error is None or reproduced_physical_failure) else "fail",
            "reproduced_physical_failure": reproduced_physical_failure,
            "prefix_verified": checkpoint_verified and (verified or suffix is None),
            "source_attempt_id": source["attempt_id"],
            "replayed_source_actions": len(reports), "checkpoint_state_digest": checkpoint_state_digest,
            "source_action_digest": source["action_digest"], "checkpoint_action_index": boundary,
            "initial_comparison": initial, "edge_comparisons": reports, "final_comparison": final_comparison,
            "post_cold_start_gate": deepcopy(self._reconstructed_cold_start),
            "snapshot_assignment": False, "controller_history": "recomputed_by_actual_controller",
            **({"AMO_history": "recomputed_by_actual_controller"}
               if source.get("native_execution", {}).get("control_source") != "articulation_joint_position_velocity" else {}),
            "command_provenance": "explicit_recorded_call_context_exactly_replayed",
            "terminal_history": "one_live_device_and_evaluator_history_from_cold_prefix",
            "scope": "mechanical_prefix_only", "native_t1_certified": False,
            "media_equivalence": "not_compared", "policy_continuation": "unsupported"}
        if suffix is not None:
            result["branch_lineage"] = {"parent_attempt_id": source["attempt_id"],
                "source_action_digest": source["action_digest"], "checkpoint_action_index": boundary,
                "prefix_verified": verified, "prefix_actions": boundary, "suffix_actions": max(0, len(trace.actions)-boundary),
                "suffix_control": "explicit_joint_efforts_only", "snapshot_assignment": False,
                "terminal_history": "reconstructed_by_prefix", "high_level_continuation": "unsupported"}
        result["valid_for_metrics"] = False
        self.result = deepcopy(result)
        return result

    def close_episode(self):
        self.native.set_native_edge_sink(None)
        self.episode = None
        return {"status": "closed"}

    def shutdown(self):
        self.close_episode()
        self.native.close()
