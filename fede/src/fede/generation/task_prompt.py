"""Role-specific task/API prompts and audited offline generation inputs."""

from __future__ import annotations

import json
from pathlib import Path

from fede_runtime.permissions import OFFLINE_DATA_ENGINE, OFFLINE_READ_APIS, information_access

from .prompts import PromptBuilder

SELF_ATTRS = frozenset({"mem", "rng", "grasp_actor", "place_actor", "move_by_displacement",
    "open_gripper", "close_gripper", "back_to_origin", "move", "try_move", "delay",
    "get_arm_pose", "gripper_opening", "held_actor", "mark"})

SYSTEM_CONTRACT = """Return one Python program in one fenced code block.
Assign a literal PROGRAM = {'schema': 'fede.program.v1'} and define ordered
block_01_... functions accepting only self. Imports and external I/O are forbidden.
Available globals: ArmTag('left'|'right'), math, np, PlanningError.
Use self.mem to persist values across blocks. Read actor.get_pose().p and
actor.get_functional_point(index, 'list') at execution time when needed.
Every returned action must be executed with self.move(action) or self.move(left, right).
grasp_actor/place_actor/move_by_displacement/open_gripper/close_gripper/back_to_origin
only BUILD actions; calling them alone does not move the robot.
For example: self.move(self.grasp_actor(self.<actor_attribute>, ArmTag('left'))).
For example: self.move(self.open_gripper(ArmTag('left'))).
Use actual listed attribute names in place of <actor_attribute>.
Allowed signatures:
self.grasp_actor(actor, arm_tag, pre_grasp_dis=0.1, grasp_dis=0, gripper_pos=0,
                 contact_point_id=None)
self.place_actor(actor, arm_tag, target_pose, functional_point_id=0, pre_dis=0.1,
                 dis=0, pre_dis_axis='grasp', is_open=True, constrain='auto')
self.move_by_displacement(arm_tag, x=0, y=0, z=0, quat=None, move_axis='world')
self.open_gripper(arm_tag, pos=1), self.close_gripper(arm_tag, pos=0)
self.back_to_origin(arm_tag), self.get_arm_pose(arm_tag), self.gripper_opening(arm_tag)
self.delay(ticks) where 0 <= ticks <= 500; self.mark(label).
Do not inspect the simulator, private fields, evaluator or completion predicates.
Do not invent methods or keyword aliases. Use only the listed actor attributes and anchors.
"""

OFFLINE_CONTRACT = """You are an offline Data Engine trajectory-generation agent.
You may read both world_fact (exact simulation truth) and robot_observable
(robot knowledge). Use scene structure, authored task phases, controller geometry,
object coordinates, contact state and other available simulation information to
produce high-quality native action trajectories efficiently. World facts are
privileged generation inputs; never relabel them as robot observations.
Read fresh snapshots with self.world_fact(), self.robot_observable(),
self.scene_metadata(), and self.task_context(). These return defensive data copies.
When available, task_context()['authored_controller'] provides the authored task
controller source and its hash; initial prompt metadata states its availability.
Actor get_pose/get_functional_point/get_contact_point read exact simulation state.
Keep the simulator and frozen grader immutable; execute all motions through the
native action API. Downstream online Skills require a separate robot-only input contract.
"""


def public_instruction(root, task):
    path = Path(root) / "description" / "task_instruction" / f"{task}.json"
    if not path.is_file():
        raise ValueError(f"public task instruction unavailable: {task}")
    data = json.loads(path.read_text())
    text = data.get("full_description")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"empty public task instruction: {task}")
    return text


def task_prompt(instruction, setup, *, mode="instruction", generator=None, feedback=None):
    generator = generator or {}
    if mode not in {"instruction", "rt_taskinfo"}:
        raise ValueError(f"unsupported prompt mode: {mode}")
    access = information_access(agent_profile=generator.get("agent_profile"),
        program_privilege=generator.get("program_privilege"),
        prompt_privilege=generator.get("prompt_privilege"))
    offline = access["agent_profile"] == OFFLINE_DATA_ENGINE
    builder = PromptBuilder(mode=mode, agent_profile=access["agent_profile"])
    contract = generator.get("system_contract") or SYSTEM_CONTRACT
    if offline:
        contract = contract.replace("Do not inspect the simulator, private fields, evaluator or completion predicates.\n", "")
        contract += "\n" + OFFLINE_CONTRACT
    builder.add("system_contract", contract)
    builder.add("information_access", json.dumps(access))
    builder.add("instruction", instruction)
    names = [str(row["name"]) for row in setup.get("actor_registry", []) if row.get("name")]
    collections = setup.get("actor_collections", {})
    anchors = setup.get("public_anchors", {})
    builder.add("manifest", json.dumps({"actor_attributes": names, "actor_collections": collections,
                                       "public_anchors": anchors}))
    if setup.get("public_workspace"):
        builder.add("workspace", json.dumps(setup["public_workspace"]))
    if names:
        builder.add("actor_access", "Use these attributes directly: " + ", ".join(
            "self." + name for name in names) + ". There is no self.actor lookup method.")
    if collections:
        builder.add("actor_collections", "Actor collections preserve their task attribute and index/key access: "
                    + ", ".join("self." + name for name in collections)
                    + ". Their leaves are the same registered actor proxies; other values are unavailable.")
    for name in ("capability_manifest", "embodiment_card", "lessons", "recovery_strategy"):
        if generator.get(name):
            value = generator[name]
            if name == "lessons":
                value = [lesson for lesson in value if not isinstance(lesson, dict)
                         or lesson.get("status") == "verified"
                         or (lesson.get("status") == "under_test" and generator.get("candidate"))]
                value = [{key: lesson[key] for key in
                          ("lesson_id", "version", "scope", "signature", "instead") if key in lesson}
                         if isinstance(lesson, dict) else lesson for lesson in value]
            builder.add(name, value if isinstance(value, str) else json.dumps(value))
    examples = generator.get("exemplars", [])
    if examples:
        if not isinstance(examples, list):
            raise ValueError("exemplars must be explicit verified train records")
        for example in examples:
            if (not isinstance(example, dict) or example.get("split") != "train"
                    or example.get("source") == "expert"
                    or not (example.get("replay", {}).get("digest_match") is True
                            or example.get("replay", {}).get("state_match") is True)
                    or example.get("replay", {}).get("verdict_match") is not True):
                raise ValueError("exemplar requires verified non-expert train provenance")
        builder.add("exemplars", json.dumps(examples))
    if access["prompt_privilege"] == "P0+P1+P2":
        for name in ("oracle_state", "world_fact", "robot_observable", "scene_metadata", "task_context"):
            builder.add(name, json.dumps(setup.get(name, {"available": False,
                "reason": "worker did not provide this channel"})))
        builder.add("prompt_privileged_access", json.dumps(setup.get("prompt_privileged_access", [])))
    if mode == "rt_taskinfo":
        public = setup.get("task_info") or setup.get("public_task_info")
        if public is None:
            raise ValueError("rt_taskinfo requested but worker supplied no public task_info")
        builder.add("rt_taskinfo", json.dumps(public))
    if feedback:
        if not offline:
            def has_world_channel(value):
                if isinstance(value, dict):
                    return bool(set(value) & {"world_fact", "oracle_state", "scene_metadata", "task_context",
                        "generation_context", "privileged_generation_context"}) or any(
                            has_world_channel(item) for item in value.values())
                return isinstance(value, (list, tuple)) and any(has_world_channel(item) for item in value)
            if has_world_channel(feedback):
                raise ValueError("online_runtime feedback contains a world-fact channel")
        if feedback.get("strategy_requirement") or feedback.get("requirement"):
            from fede_runtime.program import RECOVERY_STRATEGIES
            builder.add("recovery_contract", "PROGRAM.recovery_strategy must be one of: "
                        + ", ".join(sorted(RECOVERY_STRATEGIES)) + ". Do not invent a new enum value.")
        builder.add("feedback", json.dumps(feedback))
    return builder.build(), SELF_ATTRS | (OFFLINE_READ_APIS if offline else set()) | {name for name in names if name.isidentifier()} | set(collections) | set(anchors)
