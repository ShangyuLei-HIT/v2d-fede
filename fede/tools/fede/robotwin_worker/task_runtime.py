"""Lazy RoboTwin task setup used only inside the worker process."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import shutil
import tempfile
import time
import types
from copy import copy
from numbers import Real
from pathlib import Path
from typing import Any, ClassVar

_NATIVE_INJECTION_MODES = (
    "no_grasp",
    "slip",
    "translation",
    "rotation",
    "no_rotation",
    "wrong_action",
    "wrong_object",
)


class _TaskBackend:
    """Small adapter from the generated-program facade to a RoboTwin task."""

    _TASK_APIS: ClassVar[frozenset[str]] = frozenset(
        {
            "grasp_actor",
            "place_actor",
            "move_by_displacement",
            "move_to_pose",
            "open_gripper",
            "close_gripper",
            "back_to_origin",
            "move",
            "get_arm_pose",
        }
    )

    def __init__(self, runtime):
        self.runtime = runtime

    def _unwrap(self, value):
        if hasattr(value, "_real_actor"):
            if getattr(self.runtime, "_program_privilege", "P2") == "P2":
                from .actors import AuditedNativeActor

                return AuditedNativeActor(
                    value._real_actor,
                    value.name,
                    lambda actor, method, args: self.runtime.facade.privileged_access.append(
                        {
                            "tick": self.runtime.tick,
                            "actor": actor,
                            "method": method,
                            "args": args,
                            "source": "native_helper",
                        }
                    ),
                )
            return value._real_actor
        # ActorProxy deliberately exposes a small, simulator-independent Pose
        # record.  RoboTwin's native helpers accept a seven-element pose list
        # (or sapien.Pose), but cannot consume that record directly.  Convert
        # only our portable Pose type here; native sapien.Pose values and all
        # other user values retain their previous behavior.
        from .actors import Pose

        if isinstance(value, Pose):
            return value.as_list()
        if isinstance(value, (tuple, list)):
            return type(value)(self._unwrap(item) for item in value)
        if isinstance(value, dict):
            return {key: self._unwrap(item) for key, item in value.items()}
        return value

    def __getattr__(self, name):
        task = self.runtime.task
        if name == "mark":
            return self.runtime.mark
        if name == "held_actor":

            def held_actor(arm_tag):
                arm = str(arm_tag)
                if getattr(self.runtime, "_program_privilege", "P2") == "perceived":
                    import numpy as np

                    robot = task.robot
                    opening = getattr(robot, "get_" + arm + "_gripper_val")()
                    if opening >= 0.5:
                        return None
                    ee = np.asarray(getattr(robot, "get_" + arm + "_ee_pose")()[:3])
                    for actor_name in self.runtime.actors:
                        if actor_name not in {"wall", "table"}:
                            actor = self.runtime.facade.registry.get(actor_name)
                            if np.linalg.norm(np.asarray(actor.get_pose().p) - ee) < 0.1:
                                return actor
                    return None
                self.runtime.facade.privileged_access.append(
                    {
                        "tick": self.runtime.tick,
                        "method": "held_actor",
                        "arm": arm,
                        "privilege": "P2",
                    }
                )
                for actor_arm, actor_name in self.runtime._monitor._attached:
                    if actor_arm == arm:
                        return self.runtime.facade.registry.get(actor_name)
                return None

            return held_actor
        if name == "gripper_opening":

            def gripper_opening(arm_tag):
                robot = task.robot
                return (
                    robot.get_left_gripper_val()
                    if str(arm_tag) == "left"
                    else robot.get_right_gripper_val()
                )

            return gripper_opening
        if name not in self._TASK_APIS or not hasattr(task, name):
            raise AttributeError(name)

        def call(*args, **kwargs):
            from .executor import BudgetExceeded

            if self.runtime.spec.get("replay_only") and name != "get_arm_pose":
                raise RuntimeError("replay_only worker cannot execute native motion APIs")
            if getattr(self.runtime, "_planners_reset_pending", False) and name in {
                "grasp_actor",
                "place_actor",
                "move",
                "move_by_displacement",
                "move_to_pose",
                "back_to_origin",
            }:
                self.runtime._reset_planners()
                self.runtime._planners_reset_pending = False

            budget = getattr(self.runtime, "_active_budgets", {})
            if len(self.runtime.facade.api_calls) > int(budget.get("max_plan_calls", 200)):
                raise BudgetExceeded("native_action_budget: planning call budget exhausted")
            monitor = getattr(self.runtime, "_monitor", None)
            if monitor is not None:
                monitor.before_api(name, args, kwargs)
            result = getattr(task, name)(
                *(self._unwrap(item) for item in args),
                **{key: self._unwrap(value) for key, value in kwargs.items()},
            )
            self.runtime.sync_facade_tick()
            if getattr(task, "plan_success", True) is False:
                from .facade import PlanningError

                task.plan_success = True
                if monitor is not None:
                    monitor.emit("plan_failure", api=name, arm=str(kwargs.get("arm_tag", "")))
                raise PlanningError(name, str(kwargs.get("arm_tag", "")))
            if monitor is not None:
                monitor.after_api(name)
            return result

        return call


def _overlay_robot_dir(base: Path, name: str) -> Path:
    """Create a per-worker overlay fixing stale absolute curobo paths."""
    key = hashlib.sha256(str(base.resolve()).encode()).hexdigest()[:12]
    overlay = Path(tempfile.gettempdir()) / "fede_robotwin_assets" / f"{name}-{key}"
    overlay.mkdir(parents=True, exist_ok=True)
    curobo_template: str | None = None
    for item in base.iterdir():
        target = overlay / item.name
        if item.name == "curobo.yml" and item.suffix == ".yml":
            curobo_template = item.read_text().replace(
                "/workspace/homebody/renference/code/RoboTwin-2.0",
                str(base.parents[2]),
            )
        if target.exists() or target.is_symlink():
            continue
        if item.name.startswith("curobo") and item.suffix == ".yml":
            content = item.read_text().replace(
                "/workspace/homebody/renference/code/RoboTwin-2.0",
                str(base.parents[2]),
            )
            target.write_text(content)
            if item.name == "curobo.yml":
                curobo_template = content
        else:
            try:
                target.symlink_to(item, target_is_directory=item.is_dir())
            except OSError:
                shutil.copy2(item, target)
    # RoboTwin's dual-arm loader rewrites a shared ``curobo.yml`` to
    # ``curobo_left.yml`` and ``curobo_right.yml``.  Franka ships only the
    # shared template, so materialize both names in the worker-local overlay;
    # the reference checkout remains untouched.
    if curobo_template is not None:
        for side in ("left", "right"):
            target = overlay / f"curobo_{side}.yml"
            if not target.exists():
                target.write_text(curobo_template)
    return overlay


class RoboTwinTaskRuntime:
    @staticmethod
    def _reset_cached_task(task):
        """Reset episode attributes while retaining the expensive robot planners.

        Task expert methods can add aliases such as ``last_actor`` after setup.
        Reusing those attributes would register bodies from the previous scene
        and contaminate both policy capabilities and physics digests.
        """
        robot = getattr(task, "robot", None)
        vars(task).clear()
        type(task).__init__(task)
        if robot is not None:
            task.robot = robot

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.task = None
        self.args = {}
        self.spec = {}
        self.actors = {}
        self.actor_collections = {}
        self.public_anchors = {}
        self.public_workspace = {}
        self.facade = None
        self.recorder = None
        self.tick = 0
        self._scene_step = None
        self._active_grader = None
        self._verified_prefix_grader = None
        self._verified_prefix_tick = 0
        self._marks = []
        self._native_entities = ()
        self._control_touched = set()
        self._control_restore = None
        self._active_attempt_id = "attempt"
        self._stream_segment = 0
        self._native_action_index = 0
        self._observation_ids: set[str] = set()
        # Native expert injection is installed only for the duration of one
        # attempt.  Keeping the state on the runtime lets the scene-step hook
        # apply time-based faults (currently ``slip``) while task.move hooks
        # transform the high-level Action objects before RoboTwin executes
        # them.
        self._injection_spec: dict[str, Any] | None = None
        self._injection_restore: list[tuple[str, Any]] = []
        self._injection_events: list[dict[str, Any]] = []
        self._injection_used: dict[str, bool] = {}
        # Performance instrumentation is opt-in at episode start.  Keeping
        # it disabled by default avoids changing normal expert/replay timing.
        self._performance_probe = False
        self._performance: dict[str, Any] = {"planner_calls": []}
        self._performance_restore: list[tuple[Any, str, Any]] = []
        self._cached_task = None
        self._cached_task_key = None
        self._task_key = None
        self._setup_complete = False
        self._episodes_closed = 0

    def start(self, spec: dict[str, Any]):
        import yaml

        from fede_runtime.permissions import information_access

        access = information_access(agent_profile=spec.get("agent_profile"),
            program_privilege=spec.get("program_privilege"), prompt_privilege=spec.get("prompt_privilege"))
        spec = {**spec, **{name: access[name] for name in
            ("agent_profile", "program_privilege", "prompt_privilege")}}

        if self.task is not None:
            self.close()

        # Do not let a failed setup expose anchors from the previous episode.
        self.public_anchors = {}
        self.public_workspace = {}
        self._verified_prefix_grader = None
        self._verified_prefix_tick = 0

        # CuRobo's graph capture path is enabled by the upstream RoboTwin
        # planner.  On some otherwise valid CUDA/driver combinations the
        # capture allocator rejects the planner's warmup with
        # ``Offset increment outside graph capture``.  Keep the default
        # upstream behavior, but provide an explicit worker-local escape hatch
        # for native bring-up.  This is never a fake path: it still constructs
        # the real SAPIEN task and CuRobo planner, only without CUDA graphs.
        cache_halton = os.environ.get("FEDE_CUROBO_CACHE_HALTON_RESET") == "1"
        if cache_halton:
            from .sampling import install_halton_reset_cache

            install_halton_reset_cache()
        if os.environ.get("FEDE_CUROBO_DISABLE_CUDA_GRAPH") == "1":
            from curobo.wrap.reacher.motion_gen import MotionGenConfig

            if not getattr(MotionGenConfig.load_from_robot_config, "_fede_no_cuda_graph", False):
                original_load = MotionGenConfig.load_from_robot_config

                def load_without_graph(*args, **kwargs):
                    kwargs["use_cuda_graph"] = False
                    kwargs["use_cuda_graph_trajopt_metrics"] = False
                    return original_load(*args, **kwargs)

                load_without_graph._fede_no_cuda_graph = True
                MotionGenConfig.load_from_robot_config = staticmethod(load_without_graph)
        skip_warmup = os.environ.get("FEDE_CUROBO_SKIP_WARMUP") == "1"
        if skip_warmup:
            if os.environ.get("FEDE_CUROBO_DISABLE_CUDA_GRAPH") != "1":
                raise ValueError("skipping CuRobo warmup requires CUDA graphs disabled")
            from curobo.wrap.reacher.motion_gen import MotionGen

            if not getattr(MotionGen.warmup, "_fede_skip_warmup", False):

                def no_warmup(self, *args, **kwargs):
                    return None

                no_warmup._fede_skip_warmup = True
                MotionGen.warmup = no_warmup
        self._runtime_options = {
            "curobo_skip_warmup": skip_warmup,
            "curobo_cache_halton_reset": cache_halton,
            "curobo_cuda_graph_disabled": os.environ.get("FEDE_CUROBO_DISABLE_CUDA_GRAPH") == "1",
            "planner": "disabled_replay_only" if spec.get("replay_only") else "native_curobo",
        }

        task_name = str(spec["task"])
        config_name = str(spec.get("task_config", "demo_clean"))
        config_path = self.root / "env_cfg" / "task_config" / f"{config_name}.yml"
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        args = yaml.safe_load(config_path.read_text()) or {}
        args.update(
            {
                "task_name": task_name,
                "seed": int(spec.get("seed", 0)),
                "need_plan": True,
                "render_freq": 0,
                "save_data": False,
                "eval_mode": False,
            }
        )
        embodiment = spec.get("embodiment") or (args.get("embodiment") or ["aloha-agilex"])
        embodiment = embodiment if isinstance(embodiment, list) else [embodiment]
        args["embodiment"] = embodiment
        emb_cfg = yaml.safe_load(
            (self.root / "env_cfg" / "task_config" / "_embodiment_config.yml").read_text()
        )

        def file_for(name):
            value = emb_cfg[name]["file_path"]
            base = Path(value) if str(value).startswith("/") else (self.root / value)
            return str(_overlay_robot_dir(base.resolve(), str(name)))

        if len(embodiment) == 1:
            args["left_robot_file"] = file_for(embodiment[0])
            args["right_robot_file"] = file_for(embodiment[0])
            args["dual_arm_embodied"] = True
            args["embodiment_name"] = str(embodiment[0])
        elif len(embodiment) == 3:
            args["left_robot_file"] = file_for(embodiment[0])
            args["right_robot_file"] = file_for(embodiment[1])
            args["embodiment_dis"] = embodiment[2]
            args["dual_arm_embodied"] = False
            args["embodiment_name"] = f"{embodiment[0]}+{embodiment[1]}"
        for side in ("left", "right"):
            args[f"{side}_embodiment_config"] = yaml.safe_load(
                (Path(args[f"{side}_robot_file"]) / "config.yml").read_text()
            )
        from .compat import patch_camera_fps

        patch_camera_fps()
        module = importlib.import_module(f"envs.{task_name}")
        cls = getattr(module, task_name)
        key = (task_name, config_name, tuple(embodiment), bool(spec.get("replay_only")))
        reused = self._cached_task is not None and self._cached_task_key == key
        self.task = self._cached_task if reused else cls()
        self._cached_task = None
        self._cached_task_key = None
        self._task_key = key
        self._setup_complete = False
        self.args = args
        self.spec = dict(spec)
        self._performance_probe = bool(spec.get("performance_probe", False))
        self._performance = {"planner_calls": []}
        setup_started = time.perf_counter()
        # Pass B applies recorded drive targets and never queries a planner.
        # Keep the real URDF, scene, masses, joint initialisation and sensors;
        # omit only CuRobo construction in this explicit capability mode.
        from envs.robot.robot import Robot

        original_set_planner = Robot.set_planner
        if spec.get("replay_only"):

            def no_planner(robot, scene=None):
                from envs.robot.planner import CuroboPlanner

                robot.communication_flag = False
                # Upstream setup opens the fingers with its stateless native
                # interpolation helper. Preserve that exact 200-step path;
                # only the unused arm motion optimisers are omitted.
                robot.left_planner = robot.right_planner = types.SimpleNamespace(
                    plan_grippers=lambda now, target: CuroboPlanner.plan_grippers(None, now, target)
                )

            Robot.set_planner = no_planner
        try:
            if reused:
                self._reset_cached_task(self.task)
            self.task.setup_demo(now_ep_num=int(spec.get("episode_index", 0)), **args)
        except BaseException:
            self.close()
            raise
        finally:
            Robot.set_planner = original_set_planner
        from .actors import discover_actor_bindings

        self.actors, self.actor_collections = discover_actor_bindings(self.task)
        self.spec["setup_digest"] = self.digest()
        self.public_anchors = self._collect_public_anchors(self.task)
        from .validation import public_workspace

        try:
            self.public_workspace = public_workspace(spec, args, self.task.robot)
            if set(self.public_workspace["bounds"]) != {"left", "right"}:
                raise ValueError("embodiment requires an explicit public workspace box per arm")
        except (TypeError, ValueError):
            self.close()
            raise
        self._runtime_options["action_validation"] = {
            "version": "fede.public_action_domain.v1",
            "source_sha256": {
                name: "sha256:"
                + hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("validation.py", "facade.py")
            },
            "workspace_sha256": "sha256:"
            + hashlib.sha256(
                json.dumps(self.public_workspace, sort_keys=True).encode()
            ).hexdigest(),
        }
        actors = []
        for name, value in self.actors.items():
            actors.append({"name": name, "category": value.get_name() or name})
        self._install_performance_hooks()
        self._setup_complete = True
        info = {
            "setup_digest": self.spec["setup_digest"],
            "unstable": False,
            "actor_registry": actors,
            "actor_collections": self.actor_collections,
            "public_anchors": self.public_anchors,
            "public_workspace": self.public_workspace,
            "camera_config": {},
            "public_task_info": self.public_task_info(task_name),
            "runtime_options": self._runtime_options,
            "planner_reused": reused,
            "setup_seconds": time.perf_counter() - setup_started,
        }
        from fede_runtime.permissions import information_access

        access = information_access(agent_profile=spec.get("agent_profile"),
            program_privilege=spec.get("program_privilege"),
            prompt_privilege=spec.get("prompt_privilege"))
        info.update(agent_profile=access["agent_profile"], information_access=access)
        if access["prompt_privilege"] == "P0+P1+P2":
            info["oracle_state"] = {
                name: {
                    "position": [float(v) for v in actor.get_pose().p],
                    "quaternion": [float(v) for v in actor.get_pose().q],
                }
                for name, actor in self.actors.items()
                if name not in {"wall", "table"}
            }
            info["prompt_privileged_access"] = [
                {"actor": name, "method": "get_pose", "privilege": "P2"}
                for name in info["oracle_state"]
            ]
            info.update(world_fact=self._world_fact(), robot_observable=self._robot_summary(),
                scene_metadata=self._scene_metadata(), task_context=self._task_context(include_controller_source=False))
            info["prompt_privileged_access"] += [{"method": channel, "tick": self.tick,
                "privilege": "P2", "source": "initial_prompt"}
                for channel in ("world_fact", "scene_metadata", "task_context")]
        return info

    def _task_context(self, *, include_controller_source=True):
        from .information import task_context

        context = task_context(self.task, self.actors)
        authored = {"available": False, "reason": "task source file is unavailable"}
        # Task source is queryable by the offline facade, never as a live
        # module/class handle. Confine the read to this worker's task checkout.
        task_name = str(self.spec.get("task", ""))
        if task_name.isidentifier():
            source_path = (self.root / "envs" / (task_name + ".py")).resolve()
            try:
                source_path.relative_to(self.root.resolve())
            except ValueError:
                authored["reason"] = "task source resolves outside the task checkout"
            else:
                if source_path.is_file():
                    content = source_path.read_text(encoding="utf-8")
                    authored = {"available": True, "path": str(source_path),
                        "sha256": "sha256:" + hashlib.sha256(content.encode()).hexdigest(),
                        "source_included": bool(include_controller_source),
                        "query": "self.task_context()['authored_controller']['source']"}
                    if include_controller_source:
                        authored["source"] = content
        context["authored_controller"] = authored
        return context

    def _scene_metadata(self):
        from .information import snapshot_value

        robot = getattr(self.task, "robot", None)
        robot_state = {}
        if robot is not None:
            robot_state = {name: value for name, value in vars(robot).items()
                if not callable(value) and name not in {"scene", "engine", "renderer"}}
        return {"available": True, "basis": "world_fact", "task": self.spec.get("task"),
            "seed": self.spec.get("seed"), "embodiment": self.spec.get("embodiment"),
            "actor_collections": self.actor_collections,
            "anchors": self.public_anchors, "workspace": self.public_workspace,
            "authored_task_info": self.public_task_info(self.spec.get("task")),
            "episode_spec": snapshot_value(self.spec),
            "controller_parameters": snapshot_value(robot_state),
            "controller_geometry": snapshot_value({name: value for name, value in vars(self.task).items()
                if "pose" in name.lower() or "point" in name.lower() or "grasp" in name.lower()
                or "contact" in name.lower() or "phase" in name.lower()})}

    def public_task_info(self, task_name):
        """Read upstream authored P1 descriptions without executing task code."""
        import ast

        path = self.root / "code_gen" / "task_info.py"
        if not path.is_file():
            return {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, ast.Assign):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and value.get("task_name") == task_name:
                return {
                    key: value[key]
                    for key in ("task_name", "task_description", "actor_list")
                    if key in value
                }
        return {}

    @staticmethod
    def _collect_public_anchors(task) -> dict[str, list[float]]:
        """Expose only the task target poses needed by generated programs.

        RoboTwin task objects contain many private/grader/internal values.  A
        broad ``vars(task)`` export would violate the facade's P2 boundary.
        These two names are the reviewed, task-level target anchors used by
        the stack and handover tasks; values are copied and validated so a
        generated program cannot receive arbitrary objects or non-finite data.
        """

        names = ("block1_target_pose", "block_middle_pose")
        anchors: dict[str, list[float]] = {}
        for name in names:
            value = getattr(task, name, None)
            if not isinstance(value, (list, tuple)) or len(value) not in {3, 7}:
                continue
            if any(
                isinstance(item, bool)
                or not isinstance(item, Real)
                or not math.isfinite(float(item))
                for item in value
            ):
                continue
            anchors[name] = [float(item) for item in value]
        return anchors

    @staticmethod
    def _hash_values(values):
        import hashlib

        # PhysX may differ by a few ulps between otherwise identical worker
        # processes (especially for articulated joints).  Hash a canonical
        # decimal representation so the replay digest detects meaningful
        # state drift without treating floating-point noise as a mismatch.
        canonical = []
        for value in values:
            if isinstance(value, float):
                canonical.append(round(value, 7))
            else:
                canonical.append(value)
        return "sha256:" + hashlib.sha256(json.dumps(canonical).encode()).hexdigest()

    def _actor_values(self):
        values = []
        for name, value in sorted(self.actors.items()):
            try:
                values.append(str(name))
                values.extend(float(x) for x in value.get_pose().p)
                values.extend(float(x) for x in value.get_pose().q)
                native = getattr(value, "actor", value)
                for method in ("get_qpos", "get_qvel"):
                    getter = getattr(native, method, None)
                    if callable(getter):
                        values.append(f"{name}:{method}")
                        values.extend(float(x) for x in getter())
                for index, body in enumerate(getattr(native, "get_components", list)()):
                    if hasattr(body, "linear_velocity"):
                        values.append(f"{name}:velocity:{index}")
                        values.extend(float(x) for x in body.linear_velocity)
                        values.extend(float(x) for x in body.angular_velocity)
            except (AttributeError, TypeError, ValueError):
                continue
        return values

    def setup_digest(self):
        """Digest the deterministic scene anchors before any actions run."""
        return self._hash_values(self._actor_values())

    def digest(self):
        """Digest actor and articulation state for replay verification."""
        values = self._state_values()
        return self._hash_values(values)

    @staticmethod
    def state_comparison(expected, actual):
        """Compare original-state evidence at the frozen replay tolerance."""
        if expected is None:
            return {"state_match": None, "max_abs_error": None, "atol": 1e-6}
        maximum = 0.0
        matches = len(expected) == len(actual)
        for left, right in zip(expected, actual):
            if isinstance(left, str) or isinstance(right, str):
                matches = matches and left == right
            else:
                delta = abs(float(left) - float(right))
                if not math.isfinite(delta):
                    matches = False
                else:
                    maximum = max(maximum, delta)
        return {
            "state_match": bool(matches and maximum <= 1e-6),
            "max_abs_error": maximum,
            "atol": 1e-6,
        }

    def _state_values(self):
        """Return the state fields included in the replay digest."""
        values = self._actor_values()
        robot = getattr(self.task, "robot", None) if self.task is not None else None
        seen = set()
        if robot is not None:
            for attr in ("left_entity", "right_entity"):
                entity = getattr(robot, attr, None)
                if entity is None or id(entity) in seen:
                    continue
                seen.add(id(entity))
                try:
                    values.append(str(attr))
                    values.extend(float(x) for x in entity.get_qpos())
                    values.extend(float(x) for x in entity.get_qvel())
                except (AttributeError, TypeError, ValueError):
                    continue
            for attr in ("left_gripper_val", "right_gripper_val"):
                try:
                    values.append(float(getattr(robot, attr)))
                except (AttributeError, TypeError, ValueError):
                    pass
        return values

    def close(self):
        self._verified_prefix_grader = None
        self._verified_prefix_tick = 0
        if self.task is None:
            return
        self._restore_performance_hooks()
        self._restore_native_injection()
        self._restore_control_hook()
        if self._scene_step is not None and self.task is not None:
            try:
                self.task.scene.step = self._scene_step
            except (AttributeError, TypeError):
                pass
        # The next episode owns a different scene and needs a fresh wrapper.
        self._scene_step = None
        self._active_grader = None
        self.public_anchors = {}
        self.public_workspace = {}
        self._episodes_closed += int(self.task is not None)
        clear_freq = max(0, int(self.spec.get("clear_cache_freq", 20)))
        if self.task is not None and hasattr(self.task, "close_env"):
            self.task.close_env(
                clear_cache=bool(clear_freq and self._episodes_closed % clear_freq == 0)
            )
        if self._setup_complete:
            self._cached_task = self.task
            self._cached_task_key = self._task_key
        else:
            self._cached_task = None
            self._cached_task_key = None
        self.task = None
        self._setup_complete = False
        self.facade = None
        self.recorder = None
        self.actors = {}
        self.actor_collections = {}
        self.tick = 0
        self._marks = []
        self._observation_ids = set()
        self._monitor = None
        self._perception_source = None

    @staticmethod
    def _performance_digest(value: Any) -> str:
        """Return a compact deterministic digest for planner output.

        CuRobo/MPlib results contain numpy arrays and small status objects.  A
        canonical FEDE hash handles those values without serialising the
        trajectory into the wire response; the repr fallback keeps a failed
        diagnostic observable instead of failing the expert itself.
        """

        from fede_runtime.ids import sha256

        try:
            return sha256(value)
        except (TypeError, ValueError, OverflowError):
            return sha256({"repr": repr(value)})

    def _reset_performance_measurements(self):
        if self._performance_probe:
            self._performance = {"planner_calls": []}

    def _performance_report(self) -> dict[str, Any] | None:
        if not self._performance_probe:
            return None
        calls = list(self._performance.get("planner_calls", []))
        seconds = [float(row["seconds"]) for row in calls if "seconds" in row]
        return {
            "enabled": True,
            "planner_call_count": len(calls),
            "planner_seconds_total": float(sum(seconds)),
            "planner_seconds": seconds,
            "planner_calls": calls,
        }

    def _restore_performance_hooks(self):
        for robot, name, original in reversed(self._performance_restore):
            try:
                setattr(robot, name, original)
            except (AttributeError, TypeError):
                pass
        self._performance_restore.clear()

    def _install_performance_hooks(self):
        """Wrap native planner calls when an episode requests diagnostics."""

        self._restore_performance_hooks()
        if not self._performance_probe or self.task is None:
            return
        robot = getattr(self.task, "robot", None)
        if robot is None:
            return
        for name in ("left_plan_path", "right_plan_path"):
            original = getattr(robot, name, None)
            if not callable(original):
                continue

            def timed(*args, _original=original, _name=name, **kwargs):
                started = time.perf_counter()
                try:
                    result = _original(*args, **kwargs)
                except BaseException as exc:
                    elapsed = time.perf_counter() - started
                    self._performance.setdefault("planner_calls", []).append(
                        {
                            "name": _name,
                            "seconds": float(elapsed),
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    raise
                elapsed = time.perf_counter() - started
                self._performance.setdefault("planner_calls", []).append(
                    {
                        "name": _name,
                        "seconds": float(elapsed),
                        "status": "ok",
                        "output_digest": self._performance_digest(result),
                    }
                )
                return result

            self._performance_restore.append((robot, name, original))
            setattr(robot, name, timed)

    def _actor_value(self, name, method, args):
        actor = self.actors[name]
        value = getattr(actor, method)(*args)
        if method == "get_pose":
            from .actors import Pose

            return Pose(tuple(float(x) for x in value.p), tuple(float(x) for x in value.q))
        if method in {"get_functional_point", "get_contact_point"}:
            kind = args[1] if len(args) > 1 else "pose"
            if kind == "pose":
                from .actors import Pose

                return Pose(tuple(float(x) for x in value.p), tuple(float(x) for x in value.q))
            if kind == "p":
                return tuple(float(x) for x in value.p)
            if kind == "q":
                return tuple(float(x) for x in value.q)
        if method == "get_qpos":
            return tuple(float(x) for x in value)
        return value

    def mark(self, name):
        self._marks.append({"name": str(name), "tick": self.tick})

    def _entity_action(self, entity):
        """Read the native drive action for one unique articulation.

        RoboTwin's high-level helpers set drive targets immediately before
        calling ``scene.step``.  Capturing those targets at the step boundary
        gives replay the exact control stream instead of reconstructing it
        from the post-step policy qpos.
        """
        import numpy as np

        joints = list(entity.get_active_joints())
        drive_pos = []
        drive_vel = []
        for joint in joints:
            try:
                drive_pos.append(float(np.asarray(joint.get_drive_target()).reshape(-1)[0]))
            except (AttributeError, IndexError, TypeError, ValueError):
                drive_pos.append(0.0)
            try:
                drive_vel.append(
                    float(np.asarray(joint.get_drive_velocity_target()).reshape(-1)[0])
                )
            except (AttributeError, IndexError, TypeError, ValueError):
                drive_vel.append(0.0)
        try:
            qf = np.asarray(entity.get_qf(), dtype=np.float64).reshape(-1)
        except (AttributeError, TypeError, ValueError):
            qf = np.zeros(len(joints), dtype=np.float64)
        try:
            qpos = np.asarray(entity.get_qpos(), dtype=np.float64).reshape(-1)
        except (AttributeError, TypeError, ValueError):
            qpos = np.zeros(len(joints), dtype=np.float64)
        try:
            qvel = np.asarray(entity.get_qvel(), dtype=np.float64).reshape(-1)
        except (AttributeError, TypeError, ValueError):
            qvel = np.zeros(len(joints), dtype=np.float64)
        names = tuple(str(joint.get_name()) for joint in joints)
        return {
            "joint_names": names,
            "drive_pos": np.asarray(drive_pos, dtype=np.float64),
            "drive_vel": np.asarray(drive_vel, dtype=np.float64),
            "qf": qf,
            "qpos": qpos,
            "qvel": qvel,
        }

    def _capture_native_action(self):
        import numpy as np

        entities = []
        seen = set()
        robot = getattr(self.task, "robot", None) if self.task is not None else None
        if robot is not None:
            for attr in ("left_entity", "right_entity"):
                entity = getattr(robot, attr, None)
                if entity is not None and id(entity) not in seen:
                    seen.add(id(entity))
                    entities.append(entity)
        self._native_entities = tuple(entities)
        rows = [self._entity_action(entity) for entity in entities]
        if not rows:
            return {
                "joint_names": (),
                "drive_pos": np.empty(0, dtype=np.float64),
                "drive_vel": np.empty(0, dtype=np.float64),
                "qf": np.empty(0, dtype=np.float64),
                "qpos": np.empty(0, dtype=np.float64),
                "qvel": np.empty(0, dtype=np.float64),
                "gripper_val": np.empty(0, dtype=np.float64),
            }
        gripper_val = np.empty(0, dtype=np.float64)
        if robot is not None:
            try:
                gripper_val = np.asarray(
                    [robot.get_left_gripper_val(), robot.get_right_gripper_val()],
                    dtype=np.float64,
                )
            except (AttributeError, TypeError, ValueError):
                pass
        return {
            "joint_names": tuple(name for row in rows for name in row["joint_names"]),
            "drive_pos": np.concatenate([row["drive_pos"] for row in rows]),
            "drive_vel": np.concatenate([row["drive_vel"] for row in rows]),
            "qf": np.concatenate([row["qf"] for row in rows]),
            "qpos": np.concatenate([row["qpos"] for row in rows]),
            "qvel": np.concatenate([row["qvel"] for row in rows]),
            "gripper_val": gripper_val,
        }

    def _robot_summary(self):
        """Public proprioception only; no actor, contact, or goal-state data."""
        robot = getattr(self.task, "robot", None)
        result = {}
        for arm in ("left", "right"):
            try:
                result[arm] = {
                    "ee_pose": [
                        float(value) for value in getattr(robot, "get_" + arm + "_ee_pose")()
                    ],
                    "gripper_opening": float(getattr(robot, "get_" + arm + "_gripper_val")()),
                }
                entity = getattr(robot, arm + "_entity", None)
                for field in ("qpos", "qvel"):
                    getter = getattr(entity, "get_" + field, None)
                    if callable(getter):
                        result[arm][field] = [float(value) for value in getter()]
            except (AttributeError, TypeError, ValueError):
                result[arm] = {"available": False}
        return result

    def _joint_legality(self):
        """Preserve the native planned-path check as explicit export evidence."""
        import numpy as np

        check = getattr(self.task, "planned_joints_legal", None)
        if check is None:
            return {"joint_legal": None, "joint_legality_source": "unavailable"}
        try:
            verdict = check()
            native = bool(verdict[0] if isinstance(verdict, tuple) else verdict)
            arrays = self.recorder.stream.to_arrays() if self.recorder is not None else {}
            finite = all(
                np.isfinite(np.asarray(arrays.get(key, []))).all()
                for key in ("qpos", "qvel", "drive_pos", "drive_vel", "qf")
            )
            return {
                "joint_legal": native and finite,
                "joint_legality_source": "planned_joints_legal+finite_native_stream",
            }
        except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
            return {
                "joint_legal": False,
                "joint_legality_source": "native_check_error",
                "joint_legality_error": f"{type(exc).__name__}: {exc}",
            }

    def _scene_settled(self):
        import numpy as np

        monitor = getattr(self, "_monitor", None)
        if monitor is None or not monitor._dynamic:
            return None
        return all(
            np.linalg.norm(body.linear_velocity) < 0.01
            and np.linalg.norm(body.angular_velocity) < 0.05
            for _actor, bodies in monitor._dynamic.values()
            for body in bodies
        )

    def _world_fact(self, *, include_physics=True):
        from .information import snapshot_value

        facts = {}
        for name, actor in sorted(self.actors.items()):
            try:
                pose = actor.get_pose()
                facts[str(name)] = {
                    "position": [float(value) for value in pose.p],
                    "quaternion": [float(value) for value in pose.q],
                    "category": str(actor.get_name() or name),
                }
                if include_physics:
                    native = getattr(actor, "actor", actor)
                    for field in ("qpos", "qvel"):
                        getter = getattr(native, "get_" + field, None)
                        if callable(getter):
                            facts[str(name)][field] = snapshot_value(getter())
                    facts[str(name)]["authored_config"] = snapshot_value(getattr(actor, "config", {}))
                    bodies = []
                    links = getattr(native, "get_links", list)()
                    entities = [link.entity for link in links] if links else [native]
                    for entity in entities:
                        for body in getattr(entity, "get_components", list)():
                            if hasattr(body, "linear_velocity"):
                                bodies.append({field: snapshot_value(getattr(body, field))
                                    for field in ("linear_velocity", "angular_velocity", "mass", "inertia")
                                    if hasattr(body, field)})
                    facts[str(name)]["bodies"] = bodies
            except (AttributeError, TypeError, ValueError):
                continue
        result = {"available": True, "basis": "world_fact", "actors": facts,
            "physics_tick": int(self.tick), "source_fidelity": "native_current_state"
                if include_physics else "native_post_step"}
        if include_physics:
            scene = getattr(self.task, "scene", None)
            getter = getattr(scene, "get_contacts", None)
            contacts = []
            for contact in getter() if callable(getter) else []:
                contacts.append({"bodies": [str(getattr(getattr(body, "entity", body), "name", ""))
                    for body in getattr(contact, "bodies", ())], "points": [
                        {field: snapshot_value(getattr(point, field))
                         for field in ("position", "normal", "impulse", "separation") if hasattr(point, field)}
                        for point in getattr(contact, "points", ())]})
            result["contacts"] = {"available": callable(getter), "pairs": contacts}
        return result

    def _record_tick(self, action=None, post_action=None):
        if self.recorder is None or self.task is None:
            return
        action = action or self._capture_native_action()
        post_action = post_action or self._capture_native_action()
        self.recorder.record_tick(
            tick=self.tick,
            seg=self._stream_segment,
            drive_pos=action["drive_pos"],
            drive_vel=action["drive_vel"],
            qf=action["qf"],
            qpos=action["qpos"],
            qvel=action["qvel"],
            gripper_val=action["gripper_val"],
            api_call_id=getattr(self.facade, "_active_api_call_id", ""),
            block_idx=getattr(self.facade, "_active_block_idx", -1),
            drive_reapply=[
                int(id(entity) in self._control_touched) for entity in self._native_entities
            ],
        )
        attempt_id = self._active_attempt_id
        pre_tick = max(0, int(self.tick) - 1)
        pre_id = f"obs_{attempt_id}_{pre_tick:08d}"
        post_id = f"obs_{attempt_id}_{int(self.tick):08d}"

        def observation(sample_id, tick, state, *, post_step):
            return {
                "schema": "fede.eal.observation.v1",
                "sample_id": sample_id,
                "attempt_id": attempt_id,
                "branch_epoch": 0,
                "local_tick": int(tick),
                "physics_tick": int(tick),
                "sim_time": float(tick) / 250.0,
                "world_fact": self._world_fact(include_physics=False)
                if post_step
                else {"available": False, "source_fidelity": "native_pre_step"},
                "robot_observable": {
                    "available": True,
                    "qpos": [float(value) for value in state["qpos"]],
                    "qvel": [float(value) for value in state["qvel"]],
                    "source_fidelity": "native_post_step" if post_step else "native_pre_step",
                },
                "availability": {
                    "world_fact": bool(post_step),
                    "robot_observable": True,
                    "post_step": bool(post_step),
                },
                "source_fidelity": "native_post_step" if post_step else "native_pre_step",
            }

        if pre_id not in self._observation_ids:
            self.recorder.record_observation(observation(pre_id, pre_tick, action, post_step=False))
            self._observation_ids.add(pre_id)
        self.recorder.record_observation(
            observation(post_id, int(self.tick), post_action, post_step=True)
        )
        self._observation_ids.add(post_id)
        row = {
            "schema": "fede.eal.action.v1",
            "attempt_id": attempt_id,
            "branch_epoch": 0,
            "action_index": int(self._native_action_index),
            "native_action_index": int(self._native_action_index),
            "local_tick": pre_tick,
            "physics_tick": pre_tick,
            "physics_tick_start": pre_tick,
            "physics_tick_end": int(self.tick),
            "control_tick": pre_tick,
            "pre_sample_id": pre_id,
            "post_sample_id": post_id,
            "hold_ticks": 1,
            "action_hold_ticks": 1,
            "observation_sample_id": pre_id,
            "observation_ref": {"ref": f"observations.jsonl#{pre_id}"},
            "world_fact_ref": {"ref": f"observations.jsonl#{post_id}/world_fact"},
            "robot_observable_ref": {"ref": f"observations.jsonl#{post_id}/robot_observable"},
            "requested": {
                "drive_pos": [float(value) for value in action["drive_pos"]],
                "drive_vel": [float(value) for value in action["drive_vel"]],
                "source": "native_controller_target",
            },
            "clipped": {
                "drive_pos": [float(value) for value in action["drive_pos"]],
                "drive_vel": [float(value) for value in action["drive_vel"]],
                "source": "native_controller_target",
            },
            "applied": {
                "drive_pos": [float(value) for value in action["drive_pos"]],
                "drive_vel": [float(value) for value in action["drive_vel"]],
                "qf": [float(value) for value in action["qf"]],
            },
            "source": "robotwin_native_controller",
            "action_timing": "pre_physics_step",
            "action_status": "applied",
            "event_ids": [],
            "valid": True,
        }
        self.recorder.record_action(row)
        self._native_action_index += 1

    # ------------------------------------------------------------------
    # Native expert fault injection
    # ------------------------------------------------------------------
    @staticmethod
    def _canonical_injection(request: Any) -> dict[str, Any] | None:
        """Validate and normalize a native injection request.

        The worker accepts a small, explicit request shape instead of
        importing the orchestrator's recovery package.  This keeps the
        simulator process independently runnable while preserving the same
        seven modes from §10.5 of the implementation plan.
        """

        if request is None:
            return None
        if not isinstance(request, dict):
            raise TypeError("injection must be an object")
        mode = str(request.get("mode", ""))
        if mode not in _NATIVE_INJECTION_MODES:
            raise ValueError(f"unknown native injection mode: {mode}")
        params = request.get("params", {})
        if not isinstance(params, dict):
            raise TypeError("injection.params must be an object")
        normalized: dict[str, Any] = {
            "mode": mode,
            "params": dict(params),
            "source": str(request.get("source", "expert")),
        }
        if mode == "translation":
            delta = float(params.get("delta_m", 0.02))
            if not math.isfinite(delta) or delta <= 0 or delta > 0.25:
                raise ValueError("translation delta_m must be in (0, 0.25]")
            axis = str(params.get("axis", "x")).lower()
            if axis not in {"x", "y", "z"}:
                raise ValueError("translation axis must be x, y, or z")
            normalized["params"].update({"delta_m": delta, "axis": axis})
        elif mode == "rotation":
            degrees = float(params.get("degrees", 15.0))
            if not math.isfinite(degrees) or degrees <= 0 or degrees > 180:
                raise ValueError("rotation degrees must be in (0, 180]")
            axis = str(params.get("axis", "z")).lower()
            if axis not in {"x", "y", "z"}:
                raise ValueError("rotation axis must be x, y, or z")
            normalized["params"].update({"degrees": degrees, "axis": axis})
        elif mode == "slip":
            after_ticks = int(params.get("after_ticks", 10))
            if after_ticks < 1 or after_ticks > 2500:
                raise ValueError("slip after_ticks must be in 1..2500")
            open_value = float(params.get("open_value", 0.6))
            if not math.isfinite(open_value) or not 0.0 <= open_value <= 1.0:
                raise ValueError("slip open_value must be in [0, 1]")
            normalized["params"].update({"after_ticks": after_ticks, "open_value": open_value})
        return normalized

    @staticmethod
    def _injection_hash(spec: dict[str, Any] | None) -> str | None:
        if spec is None:
            return None
        from fede_runtime.ids import sha256

        return sha256(spec)

    def _injection_report(self) -> dict[str, Any] | None:
        if self._injection_spec is None:
            return None
        report = {
            "config": self._injection_spec,
            "sha256": self._injection_hash(self._injection_spec),
            "events": list(self._injection_events),
        }
        report["applied"] = bool(any(event.get("applied") for event in report["events"]))
        report["mode"] = self._injection_spec["mode"]
        return report

    def _restore_native_injection(self):
        """Restore bound task methods after one injected attempt."""

        if self.task is not None:
            for name, original in reversed(self._injection_restore):
                try:
                    setattr(self.task, name, original)
                except (AttributeError, TypeError):
                    pass
        self._injection_restore.clear()

    @staticmethod
    def _action_is_gripper(action: Any) -> bool:
        return str(getattr(action, "action", "")) == "gripper"

    @staticmethod
    def _action_is_close(action: Any) -> bool:
        if not RoboTwinTaskRuntime._action_is_gripper(action):
            return False
        try:
            return float(action.target_gripper_pos) <= 0.5
        except (TypeError, ValueError, AttributeError):
            return False

    @staticmethod
    def _copy_action(action: Any, **updates):
        """Copy a RoboTwin ``Action`` without requiring its class at import."""

        result = copy(action)
        for key, value in updates.items():
            setattr(result, key, value)
        return result

    @staticmethod
    def _rotate_quaternion_wxyz(quaternion, degrees: float, axis: str):
        """Apply an axis-angle rotation to RoboTwin's wxyz quaternion."""

        import numpy as np

        q = np.asarray(quaternion, dtype=float).reshape(-1)
        if q.size != 4:
            return list(quaternion)
        angle = math.radians(float(degrees)) / 2.0
        axis_values = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[axis]
        s = math.sin(angle)
        delta = np.asarray(
            [math.cos(angle), axis_values[0] * s, axis_values[1] * s, axis_values[2] * s]
        )
        # q_new = delta * q in wxyz order.
        w0, x0, y0, z0 = delta
        w1, x1, y1, z1 = q
        return [
            float(w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1),
            float(w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1),
            float(w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1),
            float(w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1),
        ]

    def _transform_native_action(self, action: Any) -> Any:
        """Apply one configured perturbation to a copied RoboTwin Action."""

        spec = self._injection_spec or {}
        mode = spec.get("mode")
        params = spec.get("params", {})
        if mode in {"translation", "rotation", "no_rotation"}:
            if self._injection_used.get("pose") or str(getattr(action, "action", "")) != "move":
                return action
            pose = getattr(action, "target_pose", None)
            if pose is None:
                return action
            values = [float(value) for value in pose]
            if len(values) != 7:
                return action
            if mode == "translation":
                axis_index = {"x": 0, "y": 1, "z": 2}[params.get("axis", "x")]
                values[axis_index] += float(params.get("delta_m", 0.02))
            elif mode == "rotation":
                values[3:] = self._rotate_quaternion_wxyz(
                    values[3:], float(params.get("degrees", 15.0)), params.get("axis", "z")
                )
            else:  # no_rotation: preserve position, replace target orientation.
                arm = str(
                    getattr(getattr(action, "arm_tag", ""), "arm", getattr(action, "arm_tag", ""))
                )
                robot = getattr(self.task, "robot", None)
                getter = (
                    getattr(robot, f"get_{arm}_ee_pose", None) if arm in {"left", "right"} else None
                )
                if getter is None:
                    return action
                current = getter()
                values[3:] = [float(value) for value in current[-4:]]
            self._injection_used["pose"] = True
            self._injection_events.append(
                {
                    "type": "action_perturbation",
                    "mode": mode,
                    "tick": int(self.tick),
                    "applied": True,
                    "arm": str(getattr(action, "arm_tag", "")),
                }
            )
            return self._copy_action(action, target_pose=values)
        return action

    def _transform_move_arguments(self, action_args):
        """Transform one task.move call's arm/action tuples."""

        mode = (self._injection_spec or {}).get("mode")
        transformed = []
        for argument in action_args:
            if argument is None or not isinstance(argument, tuple) or len(argument) != 2:
                transformed.append(argument)
                continue
            arm, actions = argument
            rows = list(actions or ())
            if mode == "no_grasp":
                before = len(rows)
                rows = [action for action in rows if not self._action_is_close(action)]
                if len(rows) != before:
                    self._injection_events.append(
                        {
                            "type": "action_perturbation",
                            "mode": mode,
                            "tick": int(self.tick),
                            "applied": True,
                            "removed": before - len(rows),
                        }
                    )
            rows = [self._transform_native_action(action) for action in rows]
            if mode == "wrong_action" and not self._injection_used.get("action"):
                applied = False
                if len(rows) >= 2:
                    # Keep the earliest reach action intact so the injected
                    # attempt still records a native prefix.  Swapping the
                    # final adjacent pair perturbs grasp/place ordering while
                    # avoiding a vacuous zero-tick attempt on tasks whose
                    # first planner call is sensitive to target ordering.
                    rows[-2], rows[-1] = rows[-1], rows[-2]
                    applied = True
                elif len(rows) == 1:
                    # Most RoboTwin move calls contain one Action.  Make that
                    # common shape injectable too: a move gets a bounded
                    # lateral offset, while a gripper command is inverted.
                    row = rows[0]
                    if str(getattr(row, "action", "")) == "move":
                        pose = list(getattr(row, "target_pose", ()) or ())
                        if len(pose) == 7:
                            pose[0] = float(pose[0]) + 0.03
                            rows[0] = self._copy_action(row, target_pose=pose)
                            applied = True
                    elif self._action_is_gripper(row):
                        try:
                            value = float(row.target_gripper_pos)
                        except (AttributeError, TypeError, ValueError):
                            value = None
                        if value is not None and math.isfinite(value):
                            rows[0] = self._copy_action(
                                row, target_gripper_pos=1.0 - max(0.0, min(1.0, value))
                            )
                            applied = True
                if applied:
                    self._injection_used["action"] = True
                    self._injection_events.append(
                        {
                            "type": "action_perturbation",
                            "mode": mode,
                            "tick": int(self.tick),
                            "applied": True,
                            "arm": str(arm),
                            "strategy": "swap" if len(rows) >= 2 else "single_action_perturbation",
                        }
                    )
            if mode == "slip" and any(self._action_is_close(action) for action in rows):
                self._injection_used.setdefault("slip_arms", set()).add(str(arm))
            transformed.append((arm, rows))
        return tuple(transformed)

    def _choose_wrong_actor(self, actor):
        """Choose a deterministic same-category actor for ``wrong_object``."""

        try:
            category = str(actor.get_name())
        except (AttributeError, TypeError):
            category = ""
        candidates = []
        for candidate in self.actors.values():
            if candidate is actor:
                continue
            try:
                if str(candidate.get_name()) == category:
                    candidates.append(candidate)
            except (AttributeError, TypeError):
                continue
        if not candidates:
            return None
        return min(candidates, key=lambda value: str(value.get_name()))

    def _actor_label(self, actor):
        """Return a stable task registry key for injection audit records."""

        for name, value in self.actors.items():
            if value is actor:
                return str(name)
        try:
            return str(actor.get_name())
        except (AttributeError, TypeError):
            return str(actor)

    def _install_native_injection(self, request: Any):
        """Install real task hooks for one expert/native attempt."""

        self._restore_native_injection()
        self._injection_spec = None
        self._injection_spec = self._canonical_injection(request)
        self._injection_events = []
        self._injection_used = {}
        if self._injection_spec is None or self.task is None:
            return

        mode = self._injection_spec["mode"]
        original_move = getattr(self.task, "move", None)
        if original_move is not None:

            def move_wrapper(task, *args, **kwargs):
                transformed = self._transform_move_arguments(args)
                result = original_move(*transformed, **kwargs)
                if mode == "slip" and self._injection_used.get("slip_arms"):
                    self._injection_used["slip_close_tick"] = int(self.tick)
                return result

            self._injection_restore.append(("move", original_move))
            self.task.move = types.MethodType(move_wrapper, self.task)

        if mode == "wrong_object":
            for name in ("grasp_actor", "place_actor"):
                original = getattr(self.task, name, None)
                if original is None:
                    continue

                def actor_wrapper(task, actor, *args, _original=original, _name=name, **kwargs):
                    replacement = self._choose_wrong_actor(actor)
                    if replacement is None:
                        self._injection_events.append(
                            {
                                "type": "action_perturbation",
                                "mode": mode,
                                "operation": _name,
                                "tick": int(self.tick),
                                "applied": False,
                                "reason": "no_same_category_actor",
                                "original": self._actor_label(actor),
                            }
                        )
                        return _original(actor, *args, **kwargs)
                    self._injection_used["actor"] = True
                    self._injection_events.append(
                        {
                            "type": "action_perturbation",
                            "mode": mode,
                            "operation": _name,
                            "tick": int(self.tick),
                            "applied": True,
                            "original": self._actor_label(actor),
                            "replacement": self._actor_label(replacement),
                        }
                    )
                    return _original(replacement, *args, **kwargs)

                self._injection_restore.append((name, original))
                setattr(self.task, name, types.MethodType(actor_wrapper, self.task))

    def _apply_native_step_injection(self):
        """Apply a time-based native perturbation before one physics step."""

        spec = self._injection_spec or {}
        if spec.get("mode") != "slip" or self._injection_used.get("slip_applied"):
            return
        close_tick = self._injection_used.get("slip_close_tick")
        if close_tick is None:
            return
        after_ticks = int(spec.get("params", {}).get("after_ticks", 10))
        if int(self.tick) < int(close_tick) + after_ticks:
            return
        robot = getattr(self.task, "robot", None)
        arms = sorted(self._injection_used.get("slip_arms", ()))
        if robot is None or not arms:
            self._injection_events.append(
                {
                    "type": "action_perturbation",
                    "mode": "slip",
                    "tick": int(self.tick),
                    "applied": False,
                    "reason": "robot_or_arm_unavailable",
                }
            )
            self._injection_used["slip_applied"] = True
            return
        value = float(spec.get("params", {}).get("open_value", 0.6))
        try:
            for arm in arms:
                robot.set_gripper(value, arm, gripper_eps=0.0)
            self._injection_events.append(
                {
                    "type": "action_perturbation",
                    "mode": "slip",
                    "tick": int(self.tick),
                    "applied": True,
                    "arms": arms,
                    "open_value": value,
                }
            )
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            self._injection_events.append(
                {
                    "type": "action_perturbation",
                    "mode": "slip",
                    "tick": int(self.tick),
                    "applied": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
        self._injection_used["slip_applied"] = True

    def _wrap_scene(self):
        scene = getattr(self.task, "scene", None)
        if scene is None or self._scene_step is not None:
            return
        original = scene.step

        def step(*args, **kwargs):
            from .executor import BudgetExceeded

            budget = getattr(self, "_active_budgets", {})
            limit = int(budget.get("max_ticks", budget.get("max_ticks_per_attempt", 15000)))
            if self._stream_segment == 0 and self.tick >= limit:
                raise BudgetExceeded("native_action_budget: tick budget exhausted")
            # Apply configured perturbations before capturing the requested
            # control target; the resulting stream therefore contains the
            # actually injected native action rather than the pre-fault one.
            self._apply_native_step_injection()
            action = self._capture_native_action()
            result = original(*args, **kwargs)
            self.tick += 1
            self._record_tick(action, self._capture_native_action())
            self._control_touched.clear()
            grader = self._active_grader
            if grader is not None:
                # Evaluate after the physics step so contact and latch
                # predicates observe the state produced by this tick.
                grader.check(self.tick)
            monitor = getattr(self, "_monitor", None)
            if monitor is not None:
                monitor.observe()
            return result

        try:
            scene.step = step
            self._scene_step = original
        except (AttributeError, TypeError):
            self._scene_step = None

    def sync_facade_tick(self):
        if self.facade is not None:
            self.facade.tick = self.tick

    def _restore_control_hook(self):
        if self._control_restore is not None:
            robot, original = self._control_restore
            robot._entity_qf = original
            self._control_restore = None
        self._control_touched.clear()

    def _install_control_hook(self):
        """Record native explicit force/drive application, including repeats.

        Upstream set_arm_joints and set_gripper both call _entity_qf first.
        Even an identical setter wakes PhysX, so a hold tick must not invent
        these calls during replay; a real native controller tick must keep them.
        """
        self._restore_control_hook()
        robot = getattr(self.task, "robot", None)
        original = getattr(robot, "_entity_qf", None)
        if original is None:
            return

        def applied(entity):
            self._control_touched.add(id(entity))
            return original(entity)

        self._control_restore = (robot, original)
        robot._entity_qf = applied

    @staticmethod
    def _apply_recorded_control(entity, positions, velocities, forces, *, reapply=False):
        import numpy as np

        for joint, position, velocity in zip(entity.get_active_joints(), positions, velocities):
            if reapply or float(joint.get_drive_target()[0]) != float(position):
                joint.set_drive_target(float(position))
            if reapply or float(joint.get_drive_velocity_target()[0]) != float(velocity):
                joint.set_drive_velocity_target(float(velocity))
        if reapply or not np.array_equal(entity.get_qf(), forces):
            entity.set_qf(forces)

    def _reset_planners(self):
        """Reset CuRobo RNGs at an attempt boundary.

        RoboTwin may keep planners alive for the whole episode.  Without a
        reset, CUDA graph/trajectory-opt seeds leak from the previous expert
        or attempt and make identical seeds produce different outcomes.
        The split-arm configuration owns planner processes, so forward the
        same reset command to those workers when present.
        """
        robot = getattr(self.task, "robot", None)
        if robot is None:
            return
        for name in ("left_planner", "right_planner"):
            planner = getattr(robot, name, None)
            for motion_name in ("motion_gen", "motion_gen_batch"):
                motion_gen = getattr(planner, motion_name, None)
                reset = getattr(motion_gen, "reset", None)
                if reset is not None:
                    try:
                        reset(reset_seed=True)
                    except (RuntimeError, TypeError, AttributeError):
                        pass
        for name in ("left_conn", "right_conn"):
            conn = getattr(robot, name, None)
            if conn is None:
                continue
            try:
                conn.send({"cmd": "reset"})
                conn.recv()
            except (EOFError, OSError, BrokenPipeError):
                pass
        if getattr(self, "_runtime_options", {}).get("curobo_cache_halton_reset"):
            from .sampling import cache_stats

            self._runtime_options["halton_reset_cache"] = cache_stats()

    def _make_facade(self, out_dir):
        import numpy as np

        from fede_runtime.fake_world import FakeWorld

        from .actors import ActorProxy
        from .facade import Facade
        from .instrument import Recorder

        self.tick = 0
        self._stream_segment = 0
        self._marks = []
        self._observation_ids = set()
        native = self._capture_native_action()
        self.recorder = (
            Recorder(
                out_dir,
                joint_names=native["joint_names"],
                articulation_names=("robot",) if native["joint_names"] else (),
            )
            if out_dir
            else None
        )
        self._wrap_scene()
        self._install_control_hook()
        actors = [
            ActorProxy(
                name,
                value.get_name() or name,
                provider=self._actor_value,
                ledger=lambda actor, method, args: self.facade.privileged_access.append(
                    {"tick": self.tick, "actor": actor, "method": method, "args": args}
                ),
                real_actor=value,
            )
            for name, value in self.actors.items()
        ]
        self._perception_source = None
        if getattr(self, "_program_privilege", "P2") == "perceived":
            from .perceived import CameraPoseSource, PerceivedNativeActor

            self._perception_source = CameraPoseSource(
                self, camera_name=str(self.spec.get("perception_camera", "head_camera"))
            )
            perceived = {
                name: PerceivedNativeActor(value, self._perception_source, name)
                for name, value in self.actors.items()
            }

            def observe(name, method, args):
                value = getattr(perceived[name], method)(*args)
                if method == "get_pose":
                    from .actors import Pose

                    return Pose(tuple(float(x) for x in value.p), tuple(float(x) for x in value.q))
                return value

            actors = [
                ActorProxy(name, value.get_name(), provider=observe, real_actor=perceived[name])
                for name, value in self.actors.items()
            ]
        backend = _TaskBackend(self)
        self.facade = Facade(
            backend=backend,
            actors=actors,
            actor_collections=self.actor_collections,
            anchors=self.public_anchors,
            workspace=self.public_workspace,
            rng=np.random.default_rng(int(self.spec.get("seed", 0))),
            stepper=lambda: self.task.scene.step(),
            tick_source=lambda: self.tick,
            information_readers=({"world_fact": self._world_fact,
                "robot_observable": self._robot_summary, "scene_metadata": self._scene_metadata,
                "task_context": self._task_context}
                if getattr(self, "_agent_profile", "offline_data_engine") == "offline_data_engine"
                and getattr(self, "_program_privilege", "P2") == "P2" else {}),
        )
        backend.facade = self.facade
        self.facade._checkpoint_digest = self.digest
        self.facade._checkpoint_values = self._state_values
        self.facade._native_action_contract = True
        from .native_monitors import NativeMonitor

        self._monitor = NativeMonitor(self)

        def block_postcondition():
            legal = self._joint_legality()
            if legal.get("joint_legal") is False:
                self._monitor.emit("joint_limit_excess", hard=True)
            event = self._monitor.hard_event()
            if event is not None:
                return event.get("payload", {}).get("failure_type", event["type"])
            return None

        self.facade._block_postcondition = block_postcondition
        # Keep a deterministic fake world available for diagnostics when a
        # task does not expose a scene step hook.
        self._fallback_world = FakeWorld(seed=int(self.spec.get("seed", 0)))
        return self.facade

    def run_attempt(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute one generated program through the restricted facade."""

        if self.task is None:
            return {"status": "infra_error", "reason": "episode is not started"}
        # Delay deterministic reset until the first actual native motion call.
        # Observation-only and hold-only programs do not consume a planner.
        self._planners_reset_pending = True
        from fede_runtime.contracts import Failure, FailureType, Observability

        from .executor import BlockExecutor, BlockTimeout, BudgetExceeded
        from .facade import ApiArgumentError, PlanningError
        from .grader import FrozenGrader

        source = request.get("program") or request.get("source")
        if not isinstance(source, str) or not source.strip():
            return {"status": "infra_error", "reason": "attempt.run requires program source"}
        self._reset_performance_measurements()
        self._active_attempt_id = str(request.get("attempt_id", "attempt"))
        self._native_action_index = 0
        out_dir = request.get("out_dir")
        grader = FrozenGrader(
            self.task,
            str(request.get("grader_version", "rtg-1")),
            sustain_checks=int(request.get("sustain_checks", 1)),
        )
        prefix_grader = self._verified_prefix_grader
        prefix_tick = self._verified_prefix_tick
        self._verified_prefix_grader = None
        self._verified_prefix_tick = 0
        if request.get("inherit_prefix_grader"):
            if prefix_grader is None and self.tick != 0:
                return {"status": "infra_error", "reason": "verified prefix grader is unavailable"}
            if prefix_grader is not None:
                if self.tick != prefix_tick:
                    return {"status": "infra_error", "reason": "verified prefix tick is stale"}
                try:
                    grader.inherit_prefix(prefix_grader, prefix_tick)
                except ValueError as exc:
                    return {"status": "infra_error", "reason": str(exc)}
        # _wrap_scene reads this dynamically and checks after every physics
        # tick, preserving RoboTwin's latch-style task predicates.
        self._active_grader = grader
        self._program_privilege = str(request.get("program_privilege", self.spec.get("program_privilege", "P2")))
        if self._program_privilege not in {"P2", "perceived"}:
            return {"status": "infra_error", "reason": "unsupported program_privilege"}
        from fede_runtime.permissions import information_access

        try:
            access = information_access(agent_profile=self.spec.get("agent_profile"),
                program_privilege=self._program_privilege, prompt_privilege=self.spec.get("prompt_privilege"))
        except ValueError as exc:
            self._active_grader = None
            return {"status": "infra_error", "reason": str(exc)}
        self._agent_profile = access["agent_profile"]
        facade = self._make_facade(out_dir)
        budgets = request.get("budgets", {}) or {}
        self._active_budgets = budgets
        executor = BlockExecutor(
            facade,
            block_timeout_s=float(budgets.get("block_timeout_s", 120)),
            attempt_timeout_s=float(budgets.get("attempt_timeout_s", 600)),
            max_ticks=int(budgets.get("max_ticks", budgets.get("max_ticks_per_attempt", 15000))),
            max_plan_calls=int(budgets.get("max_plan_calls", 200)),
        )
        try:
            if request.get("continuation_state") is not None:
                from .continuation import restore

                restore(facade, request["continuation_state"])
            self._install_native_injection(request.get("injection"))
            execution = executor.run(source, attempt_id=str(request.get("attempt_id", "attempt")))
        except BlockTimeout as exc:
            execution = None
            error = f"timeout: {exc}"
        except BudgetExceeded as exc:
            execution = None
            error = f"native_action_budget: {exc}"
        except (PlanningError, ApiArgumentError) as exc:
            execution = None
            error = f"{type(exc).__name__}: {exc}"
        except BaseException as exc:  # noqa: BLE001
            execution = None
            error = f"runtime_exception: {type(exc).__name__}: {exc}"
        self.sync_facade_tick()
        success = grader.check(facade.tick)
        paused = bool(
            request.get("pause_after_program")
            and execution is not None
            and execution.ok
            and not success
        )
        continuation_state = None
        if paused:
            from .continuation import snapshot

            try:
                continuation_state = snapshot(facade)
            except (ValueError, TypeError, RecursionError) as exc:
                execution.ok = False
                execution.error = f"ApiArgumentError: {exc}"
                paused = False
        failure_tick = int(facade.tick)
        settle_ticks = int(request.get("settle_ticks", 0))
        if settle_ticks < 0 or settle_ticks > 250:
            raise ValueError("settle_ticks must be in 0..250")
        settled_ticks = 0
        hold_ticks = (
            settle_ticks if not success else max(0, grader.sustain_checks - grader.success_checks)
        )
        contract_rejected = execution is not None and str(execution.error).startswith(
            "code_contract:"
        )
        if contract_rejected or paused:
            hold_ticks = 0
        if self._monitor._physics_invalid:
            hold_ticks = 0
        if hold_ticks:
            # Preserve the last drive targets. Every hold tick, including qf
            # and gripper side channels, goes into the immutable parent stream.
            self._restore_native_injection()
            self._stream_segment = 1
            try:
                for _ in range(hold_ticks):
                    self.task.scene.step()
                    settled_ticks += 1
                    if not success and self._scene_settled() is True:
                        break
            finally:
                self._stream_segment = 0
            self.sync_facade_tick()
            success = grader.check(facade.tick)
        verdict = grader.verdict()
        injection_report = self._injection_report()
        if self.recorder is not None:
            self.recorder.api_calls = facade.api_calls
            self.recorder.privileged_access = facade.privileged_access
            if injection_report is not None:
                self.recorder.record_event(
                    {
                        "type": "native_injection",
                        "tick": int(self.tick),
                        "injected_failure": injection_report,
                    }
                )
            stream_ref = str(self.recorder.write())
        else:
            stream_ref = None
        from fede_runtime.taxonomy import is_recoverable, stage_for_api

        def classify(message):
            for kind in FailureType:
                if str(message).startswith(kind.value):
                    return kind
            for prefix, kind in (
                ("timeout", FailureType.TIMEOUT),
                ("PlanningError", FailureType.PLAN_FAILURE),
                ("ApiArgumentError", FailureType.API_ARGUMENT),
                ("code_contract", FailureType.CODE_CONTRACT),
                ("native_action_budget", FailureType.NATIVE_ACTION_BUDGET),
            ):
                if str(message).startswith(prefix):
                    return kind
            return FailureType.RUNTIME_EXCEPTION

        if execution is None:
            failure_type = classify(error)
            failure = Failure(
                type=failure_type,
                recoverable=is_recoverable(failure_type),
                observability=Observability.OBSERVABLE,
                first_detected_tick=facade.tick,
            )
            blocks = []
        elif not execution.ok:
            failure_type = classify(execution.error)
            failure = Failure(
                type=failure_type,
                recoverable=is_recoverable(failure_type),
                stage=stage_for_api(facade.api_calls[-1]["api"] if facade.api_calls else None),
                observability=Observability.OBSERVABLE,
                first_detected_tick=facade.tick,
            )
            blocks = execution.blocks
            error = execution.error
        elif not success and not paused:
            failure = Failure(
                type=FailureType.PREMATURE_FINISH,
                recoverable=True,
                observability=Observability.OBSERVABLE,
                first_detected_tick=facade.tick,
            )
            blocks = execution.blocks
            error = "premature_finish"
        else:
            failure = None
            blocks = execution.blocks
            error = None
        result = {
            "status": "invalid_vacuous"
            if contract_rejected
            else ("physics_invalid" if self._monitor._physics_invalid else "valid"),
            **self._joint_legality(),
            "attempt_id": request.get("attempt_id"),
            "verdict": verdict.to_dict(),
            "failure": failure.to_dict() if failure else None,
            "blocks": blocks,
            "marks": list(self._marks),
            "error": error,
            "ticks": facade.tick,
            "paused": paused,
            "continuation_state": continuation_state,
            "stream_ref": stream_ref,
            "state_digest": self.digest(),
            "state_values": self._state_values(),
            "robot_summary": self._robot_summary(),
            "privileged_access": facade.privileged_access,
            "api_call_count": len(facade.api_calls),
            "program_privilege": self._program_privilege,
            "prompt_privilege": access["prompt_privilege"],
            "agent_profile": self._agent_profile,
            "information_access": access,
            "p2_access_count": len(facade.privileged_access),
            "perception_observations": (
                self._perception_source.observations if self._perception_source else []
            ),
            "events": self._monitor.events,
            "monitor_config": self._monitor.config,
            "protocol_provenance": grader.protocol_provenance(),
            "grader_tick_offset": grader.tick_offset,
            "runtime_options": getattr(self, "_runtime_options", {}),
            "settle": {
                "requested_ticks": settle_ticks,
                "ticks": settled_ticks,
                "failure_tick": failure_tick,
                "checkpoint_tick": int(facade.tick),
                "recorded": bool(settled_ticks and self.recorder is not None),
                "settled": self._scene_settled(),
            },
        }
        if access["world_fact_read"]:
            result["generation_context"] = {"basis": "privileged_generation_context",
                "world_fact": self._world_fact(), "robot_observable": self._robot_summary(),
                "scene_metadata": self._scene_metadata(), "task_context": self._task_context(include_controller_source=False)}
        performance = self._performance_report()
        if performance is not None:
            result["performance"] = performance
        if injection_report is not None:
            result["injected_failure"] = injection_report
        if request.get("debug_state"):
            result["state_values"] = self._state_values()
        self._restore_native_injection()
        self._active_grader = None
        return result

    def recover(self, request: dict[str, Any]) -> dict[str, Any]:
        """Restore a recorded prefix and execute one recovery child.

        ``attempt.recover`` is intentionally a small protocol boundary: the
        caller starts the episode, this method replays the parent stream to a
        checkpoint, and the same live scene is then used for the child
        program.  A missing expected checkpoint digest is reported explicitly
        as ``unavailable``; it is never treated as a successful digest gate.
        """
        if self.task is None:
            return {"status": "infra_error", "reason": "episode is not started"}

        stream_ref = request.get("stream_ref") or (request.get("parent") or {}).get("stream_ref")
        if not isinstance(stream_ref, str) or not Path(stream_ref).is_file():
            return {
                "status": "infra_error",
                "reason": "attempt.recover requires an existing stream_ref",
                "attempt_id": request.get("attempt_id"),
            }
        try:
            checkpoint_tick = int(request["checkpoint_tick"])
        except (KeyError, TypeError, ValueError):
            return {
                "status": "infra_error",
                "reason": "attempt.recover requires checkpoint_tick",
                "attempt_id": request.get("attempt_id"),
            }
        if checkpoint_tick < 0:
            return {
                "status": "infra_error",
                "reason": "checkpoint_tick must be nonnegative",
                "attempt_id": request.get("attempt_id"),
            }
        checkpoint_kind = str(request.get("checkpoint_kind", "failure_settled"))
        if checkpoint_kind not in {"failure_settled", "pre_failure_block"}:
            return {
                "status": "infra_error",
                "reason": f"unsupported checkpoint_kind: {checkpoint_kind}",
                "attempt_id": request.get("attempt_id"),
            }

        expected_checkpoint_digest = request.get("expected_checkpoint_digest")
        if request.get("require_checkpoint_digest") and not expected_checkpoint_digest:
            return {"status": "restore_failed", "reason": "missing_checkpoint_digest"}
        prefix = (
            self.replay(
                {
                    "attempt_id": f"{request.get('attempt_id', 'recovery')}-prefix",
                    "grader_version": str(request.get("grader_version", "rtg-1")),
                    "sustain_checks": int(request.get("sustain_checks", 1)),
                    "stream_ref": stream_ref,
                    "checkpoint_tick": checkpoint_tick,
                    "stop_at_checkpoint": True,
                    "expected_checkpoint_digest": expected_checkpoint_digest,
                    "expected_checkpoint_values": request.get("expected_checkpoint_values"),
                }
            )
            if checkpoint_tick
            else {
                "status": "valid",
                "checkpoint_state_digest": self.digest(),
                "checkpoint_digest_match": (
                    None
                    if expected_checkpoint_digest is None
                    else self.digest() == expected_checkpoint_digest
                ),
                "replayed_ticks": 0,
            }
        )
        actual_checkpoint_digest = prefix.get("checkpoint_state_digest")
        digest_match = prefix.get("checkpoint_digest_match")
        state_match = digest_match is True or prefix.get("checkpoint_state_match") is True
        digest_status = (
            "unavailable"
            if expected_checkpoint_digest is None
            else "match"
            if digest_match is True
            else "mismatch"
        )
        checkpoint = {
            "kind": checkpoint_kind,
            "tick": checkpoint_tick,
            "status": prefix.get("status"),
            "state_digest": actual_checkpoint_digest,
            "expected_state_digest": expected_checkpoint_digest,
            "digest_match": digest_match,
            "state_match": state_match,
            "state_comparison": prefix.get("checkpoint_state_comparison"),
            "digest_status": digest_status,
            "replayed_ticks": prefix.get("replayed_ticks"),
        }
        if prefix.get("status") != "valid":
            return {
                "schema": "fede.native.recovery.v1",
                "status": "restore_failed",
                "attempt_id": request.get("attempt_id"),
                "attempt_kind": "recovery",
                "parent_attempt_id": request.get("parent_attempt_id"),
                "checkpoint": checkpoint,
                "checkpoint_replay": prefix,
                "reason": prefix.get("reason", "checkpoint prefix replay failed"),
            }
        if expected_checkpoint_digest is not None and not state_match:
            return {
                "schema": "fede.native.recovery.v1",
                "status": "restore_failed",
                "attempt_id": request.get("attempt_id"),
                "attempt_kind": "recovery",
                "parent_attempt_id": request.get("parent_attempt_id"),
                "checkpoint": checkpoint,
                "checkpoint_replay": prefix,
                "reason": "checkpoint_digest_mismatch",
            }

        # ``replay`` deliberately bypasses the scene wrapper.  If a caller
        # reuses an episode after an expert attempt, restore the original step
        # method before run_attempt installs its own recorder/grader wrapper.
        if self._scene_step is not None:
            try:
                self.task.scene.step = self._scene_step
            except (AttributeError, TypeError):
                pass
            self._scene_step = None

        program = request.get("program") or request.get("source")
        if not isinstance(program, str) or not program.strip():
            return {
                "schema": "fede.native.recovery.v1",
                "status": "infra_error",
                "attempt_id": request.get("attempt_id"),
                "attempt_kind": "recovery",
                "parent_attempt_id": request.get("parent_attempt_id"),
                "checkpoint": checkpoint,
                "checkpoint_replay": prefix,
                "reason": "attempt.recover requires recovery program source",
            }
        child_request = dict(request)
        child_request["program"] = program
        child_request["inherit_prefix_grader"] = True
        child_request.setdefault("attempt_kind", "recovery")
        if request.get("require_checkpoint_digest"):
            from fede_runtime.program import ProgramError, parse_program

            try:
                parsed = parse_program(
                    program, self_attrs=set(dir(self.facade)) if self.facade else None
                )
                if not parsed.metadata.get("recovery_strategy"):
                    raise ProgramError("recovery_strategy is required")
            except ProgramError as exc:
                return {"status": "invalid_program", "reason": str(exc)}
        # Native planning helpers treat a previous planning failure as sticky.
        # Prefix replay must clear that harness flag before branching.
        if hasattr(self.task, "plan_success"):
            self.task.plan_success = True
        child = self.run_attempt(child_request)
        parent_before = request.get("parent_bundle_sha256_before")
        parent_after = request.get("parent_bundle_sha256_after")
        immutable = (
            None if parent_before is None or parent_after is None else parent_before == parent_after
        )
        return {
            "schema": "fede.native.recovery.v1",
            "status": child.get("status", "infra_error"),
            "attempt_id": request.get("attempt_id"),
            "attempt_kind": "recovery",
            "parent_attempt_id": request.get("parent_attempt_id"),
            "recovery_strategy": request.get("recovery_strategy"),
            "checkpoint": checkpoint,
            "checkpoint_replay": prefix,
            "recovery": child,
            "parent_bundle_sha256_before": parent_before,
            "parent_bundle_sha256_after": parent_after,
            "parent_bundle_immutable": immutable,
        }

    def run_expert(self, request: dict[str, Any]) -> dict[str, Any]:
        source = request.get("program") or request.get("source")
        if isinstance(source, str) and source.strip():
            return self.run_attempt(request)
        self._verified_prefix_grader = None
        self._verified_prefix_tick = 0
        if self.task is None or not hasattr(self.task, "play_once"):
            return {"status": "infra_error", "reason": "task has no expert play_once"}
        from fede_runtime.permissions import information_access

        from .grader import FrozenGrader

        access = information_access(agent_profile=self.spec.get("agent_profile"),
            program_privilege=self.spec.get("program_privilege"), prompt_privilege=self.spec.get("prompt_privilege"))
        self._agent_profile = access["agent_profile"]
        self._program_privilege = access["program_privilege"]

        self._reset_planners()
        self._reset_performance_measurements()
        self._active_attempt_id = str(request.get("attempt_id", "expert"))
        self._native_action_index = 0
        grader = FrozenGrader(self.task, sustain_checks=int(request.get("sustain_checks", 1)))
        self._active_grader = grader
        facade = self._make_facade(request.get("out_dir"))
        try:
            self._install_native_injection(request.get("injection"))
            self.task.play_once()
            self.sync_facade_tick()
            grader.check(facade.tick)
            # Explicit strict campaigns append recorded hold ticks so their
            # final predicate is observed over the configured physical window.
            hold_ticks = max(0, grader.sustain_checks - grader.success_checks)
            if grader.first_success_tick is not None and hold_ticks:
                self._stream_segment = 1
                try:
                    for _ in range(hold_ticks):
                        self.task.scene.step()
                finally:
                    self._stream_segment = 0
                self.sync_facade_tick()
            verdict = grader.verdict()
            injection_report = self._injection_report()
            if injection_report is not None and self.recorder is not None:
                self.recorder.record_event(
                    {
                        "type": "native_injection",
                        "tick": int(self.tick),
                        "injected_failure": injection_report,
                    }
                )
            stream_ref = str(self.recorder.write()) if self.recorder is not None else None
            self._restore_native_injection()
            self._active_grader = None
            result = {
                "status": "valid",
                **self._joint_legality(),
                "attempt_id": request.get("attempt_id"),
                "verdict": verdict.to_dict(),
                "ticks": facade.tick,
                "stream_ref": stream_ref,
                "state_digest": self.digest(),
                "state_values": self._state_values(),
                "protocol_provenance": grader.protocol_provenance(),
            }
            performance = self._performance_report()
            if performance is not None:
                result["performance"] = performance
            if injection_report is not None:
                result["injected_failure"] = injection_report
        except BaseException as exc:  # noqa: BLE001
            injection_report = self._injection_report()
            self._restore_native_injection()
            self._active_grader = None
            result = {
                "status": "infra_error",
                "reason": f"expert execution failed: {type(exc).__name__}: {exc}",
                "attempt_id": request.get("attempt_id"),
            }
            if injection_report is not None:
                result["injected_failure"] = injection_report
            return result
        return result

    def replay(self, request: dict[str, Any]) -> dict[str, Any]:
        """Replay a recorded native stream without invoking a planner.

        The caller is responsible for starting a fresh episode with the same
        spec before asking for replay.  This mirrors RoboTwin's own two-pass
        collection path: planning happens in pass A, and pass B only applies
        the recorded drive targets to the rebuilt scene.  When ``video_output``
        is supplied, selected replay frames are captured from the task's head
        camera and encoded as an MP4 while the same replay is running.
        """
        self._verified_prefix_grader = None
        self._verified_prefix_tick = 0
        if self.task is None:
            return {
                "status": "infra_error",
                "reason": "episode is not started",
                "attempt_id": request.get("attempt_id"),
            }
        import numpy as np

        from fede_runtime.ids import sha256_bytes
        from fede_runtime.stream import read_stream, stream_digest

        stream_path = request.get("stream_ref") or request.get("stream_path")
        if not isinstance(stream_path, str) or not Path(stream_path).exists():
            return {
                "status": "infra_error",
                "reason": "replay requires an existing stream_ref",
                "attempt_id": request.get("attempt_id"),
            }
        appearance = None
        try:
            stream = read_stream(stream_path)
            if request.get("visual_augmentation"):
                from .appearance import VisualAugmentation

                appearance = VisualAugmentation(self, request["visual_augmentation"])
            drive_pos = np.asarray(stream.get("drive_pos", []), dtype=np.float64)
            drive_vel = np.asarray(stream.get("drive_vel", []), dtype=np.float64)
            qf_rows = np.asarray(stream.get("qf", []), dtype=np.float64)
            gripper_rows = np.asarray(stream.get("gripper_val", []), dtype=np.float64)
            ticks = np.asarray(stream.get("tick", []), dtype=np.int64)
            control_reapply = stream.get("drive_reapply")
            if drive_pos.ndim != 2 or drive_vel.shape != drive_pos.shape:
                raise ValueError("drive target arrays have incompatible shapes")
            if qf_rows.shape != drive_pos.shape:
                qf_rows = np.zeros_like(drive_pos)
            if gripper_rows.shape not in {(drive_pos.shape[0], 2), (0,)}:
                gripper_rows = np.empty(0, dtype=np.float64)

            robot = getattr(self.task, "robot", None)
            entities = []
            seen = set()
            if robot is not None:
                for attr in ("left_entity", "right_entity"):
                    entity = getattr(robot, attr, None)
                    if entity is not None and id(entity) not in seen:
                        seen.add(id(entity))
                        entities.append(entity)
            joint_counts = [len(entity.get_active_joints()) for entity in entities]
            if len(ticks) == 0 and drive_pos.shape == (0, 0):
                # A pure memory/observation block has no control rows. It can
                # still be restored at the unchanged episode setup boundary.
                drive_pos = np.empty((0, sum(joint_counts)), dtype=np.float64)
                drive_vel = np.empty_like(drive_pos)
                qf_rows = np.empty_like(drive_pos)
            if control_reapply is not None:
                control_reapply = np.asarray(control_reapply, dtype=np.uint8)
                if control_reapply.shape != (len(ticks), len(entities)):
                    raise ValueError("drive_reapply must align with ticks and native articulations")
            if sum(joint_counts) != drive_pos.shape[1]:
                raise ValueError(
                    f"stream has {drive_pos.shape[1]} joints, scene expects {sum(joint_counts)}"
                )
            # Reconstruct planned arm paths from the executed drive targets.
            # A fresh worker otherwise has empty paths and its legality check
            # vacuously succeeds, even for a polluted replay stream.
            if robot is not None:
                offsets = {id(entity): sum(joint_counts[:i]) for i, entity in enumerate(entities)}
                for arm in ("left", "right"):
                    entity = getattr(robot, arm + "_entity", None)
                    joints = getattr(robot, arm + "_arm_joints", ())
                    if entity is None or not joints:
                        continue
                    names = [joint.get_name() for joint in entity.get_active_joints()]
                    columns = [
                        offsets[id(entity)] + names.index(joint.get_name()) for joint in joints
                    ]
                    rows = (
                        int(request.get("checkpoint_tick", len(drive_pos)))
                        if request.get("stop_at_checkpoint")
                        else len(drive_pos)
                    )
                    setattr(
                        self.task, arm + "_joint_path", [{"position": drive_pos[:rows, columns]}]
                    )
            original_step = self._scene_step or self.task.scene.step
            self.tick = 0
            self.facade = None
            self.recorder = None
            video_output = request.get("video_output")
            video_writer = None
            video_frames = 0
            video_stride = max(1, int(request.get("video_stride", 20)))
            video_fps = max(1, int(request.get("video_fps", 15)))
            video_camera = str(request.get("video_camera", "head_camera"))
            video_last_tick = -1
            observation_output = request.get("observation_output")
            observation_stride = max(1, int(request.get("frame_every_ticks", 15)))
            observation_ticks = request.get("observation_ticks")
            if observation_ticks is not None:
                observation_ticks = {int(value) for value in observation_ticks}
                if any(value < 1 or value > len(drive_pos) for value in observation_ticks):
                    raise ValueError("observation_ticks must refer to recorded stream rows")
            observation_rows = {"frame_tick": []}
            observation_last_tick = -1

            def capture_observation_frame(force: bool = False) -> None:
                nonlocal observation_last_tick
                row_tick = self.tick + 1
                if not observation_output or row_tick == observation_last_tick:
                    return
                if observation_ticks is not None:
                    if row_tick not in observation_ticks:
                        return
                elif not force and self.tick % observation_stride:
                    return
                manager = getattr(self.task, "cameras", None)
                if manager is None:
                    raise ValueError("observation capture requires native cameras")
                self.task._update_render()
                manager.update_picture()
                cameras = list(zip(manager.static_camera_list, manager.static_camera_name))
                if getattr(manager, "collect_wrist_camera", False):
                    cameras += [
                        (manager.left_camera, "left_camera"),
                        (manager.right_camera, "right_camera"),
                    ]
                if not cameras:
                    raise ValueError("no native observation cameras configured")
                for camera, camera_name in cameras:
                    rgb = (
                        (np.asarray(camera.get_picture("Color"))[..., :3] * 255)
                        .clip(0, 255)
                        .astype(np.uint8)
                    )
                    depth = -np.asarray(camera.get_picture("Position"))[..., 2].astype(np.float32)
                    segmentation = np.asarray(camera.get_picture("Segmentation"))[..., 1].astype(
                        np.uint32
                    )
                    for suffix, value in (
                        ("rgb", rgb),
                        ("depth", depth),
                        ("segmentation", segmentation),
                    ):
                        observation_rows.setdefault(f"{camera_name}__{suffix}", []).append(
                            value.copy()
                        )
                    for suffix, value in (
                        ("intrinsic", camera.get_intrinsic_matrix()),
                        ("world_from_camera_gl", camera.get_model_matrix()),
                        ("camera_from_world_cv", camera.get_extrinsic_matrix()),
                    ):
                        observation_rows.setdefault(f"{camera_name}__{suffix}", []).append(
                            np.asarray(value).copy()
                        )
                observation_rows["frame_tick"].append(int(row_tick))
                observation_last_tick = row_tick

            def capture_video_frame(force: bool = False) -> None:
                nonlocal video_writer, video_frames, video_last_tick
                if not video_output or not hasattr(self.task, "cameras"):
                    return
                if not force and (self.tick - 1) % video_stride != 0:
                    return
                try:
                    import imageio.v2 as imageio

                    self.task._update_render()
                    self.task.cameras.update_picture()
                    rgb = self.task.cameras.get_rgb()[video_camera]["rgb"]
                    if video_writer is None:
                        target = Path(str(video_output))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        video_writer = imageio.get_writer(
                            str(target),
                            fps=video_fps,
                            codec="libx264",
                            pixelformat="yuv420p",
                            macro_block_size=1,
                        )
                    video_writer.append_data(rgb)
                    video_frames += 1
                    video_last_tick = self.tick
                except BaseException:
                    if video_writer is not None:
                        video_writer.close()
                        video_writer = None
                    raise

            grader = None
            from .grader import FrozenGrader

            grader = FrozenGrader(
                self.task,
                str(request.get("grader_version", "rtg-1")),
                sustain_checks=int(request.get("sustain_checks", 1)),
            )
            from .native_monitors import NativeMonitor

            replay_monitor = NativeMonitor(self)
            checkpoint_tick = request.get("checkpoint_tick")
            if checkpoint_tick is not None:
                checkpoint_tick = int(checkpoint_tick)
                if checkpoint_tick < 1 or checkpoint_tick > drive_pos.shape[0]:
                    raise ValueError("checkpoint_tick must be within the recorded stream")
            stop_at_checkpoint = bool(request.get("stop_at_checkpoint", False))

            def apply_row(index: int) -> None:
                row_offset = 0
                for entity_index, (entity, count) in enumerate(zip(entities, joint_counts)):
                    end = row_offset + count
                    positions = drive_pos[index, row_offset:end]
                    velocities = drive_vel[index, row_offset:end]
                    self._apply_recorded_control(
                        entity,
                        positions,
                        velocities,
                        qf_rows[index, row_offset:end],
                        reapply=bool(control_reapply[index, entity_index])
                        if control_reapply is not None
                        else False,
                    )
                    row_offset = end
                if robot is not None:
                    if gripper_rows.shape == (drive_pos.shape[0], 2):
                        values = gripper_rows[index]
                    else:
                        try:
                            values = np.asarray(
                                robot.get_normal_real_gripper_val(), dtype=np.float64
                            )
                        except (AttributeError, TypeError, ValueError):
                            values = np.empty(0, dtype=np.float64)
                    if values.shape == (2,):
                        try:
                            robot.left_gripper_val = float(values[0])
                            robot.right_gripper_val = float(values[1])
                        except (AttributeError, TypeError, ValueError):
                            pass
                # Native qpos in row N is the pre-step state. Capture here so
                # its image carries the same row tick and state, not N+1.
                capture_observation_frame()
                original_step()
                self.tick += 1
                capture_video_frame()
                # Calling check_success every tick also reproduces RoboTwin's
                # latch semantics for click/press tasks.
                grader.check(self.tick)
                replay_monitor.observe()
                if replay_monitor._physics_invalid:
                    grader.physics_invalid = True

            prefix_ticks = checkpoint_tick if checkpoint_tick is not None else 0
            if checkpoint_tick is not None:
                for index in range(checkpoint_tick):
                    apply_row(index)
                checkpoint_state_digest = self.digest()
                expected_checkpoint_digest = request.get("expected_checkpoint_digest")
                checkpoint_digest_match = (
                    None
                    if expected_checkpoint_digest is None
                    else checkpoint_state_digest == str(expected_checkpoint_digest)
                )
                comparison = self.state_comparison(
                    request.get("expected_checkpoint_values"), self._state_values()
                )
                checkpoint_state_match = (
                    checkpoint_digest_match is True or comparison["state_match"] is True
                )
                if checkpoint_digest_match is False and not checkpoint_state_match:
                    return {
                        "status": "infra_error",
                        "failure_class": "checkpoint_digest_mismatch",
                        "reason": "native prefix replay did not reproduce checkpoint digest",
                        "attempt_id": request.get("attempt_id"),
                        "checkpoint_tick": checkpoint_tick,
                        "checkpoint_state_digest": checkpoint_state_digest,
                        "expected_checkpoint_digest": expected_checkpoint_digest,
                        "checkpoint_digest_match": False,
                        "checkpoint_state_comparison": comparison,
                    }
                if stop_at_checkpoint:
                    if checkpoint_state_match and not replay_monitor._physics_invalid:
                        self._verified_prefix_grader = grader
                        self._verified_prefix_tick = self.tick
                    stream_bytes = Path(stream_path).read_bytes()
                    return {
                        "status": "physics_invalid" if replay_monitor._physics_invalid else "valid",
                        "attempt_id": request.get("attempt_id"),
                        "ticks": self.tick,
                        "replayed_ticks": checkpoint_tick,
                        "checkpoint_tick": checkpoint_tick,
                        "checkpoint_state_digest": checkpoint_state_digest,
                        "checkpoint_digest_match": checkpoint_digest_match,
                        "checkpoint_state_match": checkpoint_state_match,
                        "checkpoint_state_comparison": comparison,
                        "stream_digest": stream_digest(stream),
                        "stream_sha256": sha256_bytes(stream_bytes),
                        "native_replay": True,
                        "replay_mode": "prefix_checkpoint",
                    }

            start_index = checkpoint_tick if checkpoint_tick is not None else 0
            for index in range(start_index, drive_pos.shape[0]):
                apply_row(index)
            if hasattr(self.task, "plan_success"):
                self.task.plan_success = True
            if video_output and video_last_tick != self.tick:
                capture_video_frame(force=True)
            if observation_output:
                observation_path = Path(observation_output)
                observation_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    observation_path,
                    **{key: np.asarray(values) for key, values in observation_rows.items()},
                )
            if video_writer is not None:
                video_writer.close()
                video_writer = None
            verdict = grader.verdict()
            stream_bytes = Path(stream_path).read_bytes()
            state_digest = self.digest()
            expected_state_digest = request.get("expected_state_digest")
            final_comparison = self.state_comparison(
                request.get("expected_state_values"), self._state_values()
            )
            result = {
                "status": "physics_invalid" if replay_monitor._physics_invalid else "valid",
                "attempt_id": request.get("attempt_id"),
                "ticks": self.tick,
                "replayed_ticks": int(len(ticks) if len(ticks) else drive_pos.shape[0]),
                "stream_digest": stream_digest(stream),
                "stream_sha256": sha256_bytes(stream_bytes),
                "state_digest": state_digest,
                "expected_state_digest": expected_state_digest,
                "state_values": self._state_values(),
                "state_comparison": final_comparison,
                "state_match": (
                    state_digest == expected_state_digest or final_comparison["state_match"] is True
                )
                if expected_state_digest is not None
                else None,
                "digest_match": (
                    None
                    if expected_state_digest is None
                    else state_digest == str(expected_state_digest)
                ),
                "setup_digest": self.spec.get("setup_digest") or self.digest(),
                "verdict": verdict.to_dict(),
                "native_replay": True,
                "control_application": "recorded_reapply_mask"
                if control_reapply is not None
                else "changed_values_only_legacy",
                "protocol_provenance": grader.protocol_provenance(),
                "events": replay_monitor.events,
                "replay_mode": "checkpoint_suffix" if checkpoint_tick is not None else "full",
            }
            if appearance is not None:
                result["visual_augmentation"] = appearance.receipt
            if video_output:
                result.update(
                    {
                        "video": str(video_output),
                        "video_frames": int(video_frames),
                        "video_fps": int(video_fps),
                        "video_stride": int(video_stride),
                    }
                )
            if observation_output:
                result.update(
                    observation_ref=str(observation_path),
                    observation_frames=len(observation_rows["frame_tick"]),
                    observation_depth_units="metres",
                    observation_segmentation="actor_uint32",
                )
            if request.get("debug_state"):
                result["state_values"] = self._state_values()
            if checkpoint_tick is not None:
                result["prefix_ticks"] = prefix_ticks
                result["suffix_ticks"] = int(drive_pos.shape[0] - checkpoint_tick)
                result["checkpoint_tick"] = checkpoint_tick
                result["checkpoint_state_digest"] = checkpoint_state_digest
                result["expected_checkpoint_digest"] = expected_checkpoint_digest
                result["checkpoint_digest_match"] = checkpoint_digest_match
            return result
        except BaseException as exc:  # noqa: BLE001
            video_close_warning = None
            if "video_writer" in locals() and video_writer is not None:
                try:
                    video_writer.close()
                except BaseException as close_exc:  # noqa: BLE001
                    video_close_warning = f"{type(close_exc).__name__}: {close_exc}"
            result = {
                "status": "infra_error",
                "reason": f"native replay failed: {type(exc).__name__}: {exc}",
                "attempt_id": request.get("attempt_id"),
            }
            if video_close_warning is not None:
                result["video_close_warning"] = video_close_warning
            return result
        finally:
            if appearance is not None:
                appearance.restore()

    def render(self, request: dict[str, Any]) -> dict[str, Any]:
        """Minimal Pass B hook: replay, then optionally save one RGB frame."""
        replay_started = time.perf_counter()
        result = self.replay(request)
        replay_seconds = time.perf_counter() - replay_started
        if result.get("status") != "valid":
            result["replay_seconds"] = float(replay_seconds)
            return result
        output = request.get("output") or request.get("out_dir")
        frame = None
        camera_frame_seconds = None
        if output and hasattr(self.task, "save_camera_rgb"):
            target = Path(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            frame_started = time.perf_counter()
            try:
                self.task.save_camera_rgb(str(target))
                frame = str(target)
            except BaseException as exc:  # noqa: BLE001
                result["render_warning"] = f"frame capture failed: {type(exc).__name__}: {exc}"
            finally:
                camera_frame_seconds = time.perf_counter() - frame_started
        elif output:
            result["render_warning"] = "task has no save_camera_rgb hook"
        result.update(
            {
                "rendered": frame is not None,
                "frame": frame,
                "replay_seconds": float(replay_seconds),
                "camera_frame_seconds": (
                    None if camera_frame_seconds is None else float(camera_frame_seconds)
                ),
            }
        )
        return result
