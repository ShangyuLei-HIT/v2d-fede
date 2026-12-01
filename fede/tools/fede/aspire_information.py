"""Read-only information channels for FEDE's custom Aspire Data Engine."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

OFFLINE_FUNCTIONS = ("world_fact", "robot_observable", "scene_metadata", "task_context")
OFFLINE_CONTRACT = """You are an offline Data Engine trajectory-generation agent.
Read both exact simulation world facts and robot knowledge using world_fact(),
robot_observable(), scene_metadata(), and task_context(). These return data copies,
never live simulator handles. World facts include object/robot poses, physical
state, contacts and native task status. task_context() provides authored task,
controller and geometry source with hashes. Use these facts to improve trajectory
generation speed and quality; keep their provenance separate from robot observations.
For any additional native simulation field, use world_fact(section='data'|'model'|
'task'|'object', field='field_name'); queryable_fields lists available names.
Execute native robot actions normally. Do not reset, teleport, mutate the simulator
or frozen grader, or relabel privileged facts as deployable robot knowledge.
"""


def json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"available": False, "reason": "nonfinite"}
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if type(value).__module__.split(".")[0] == "numpy":
        return json_value(value.tolist())
    return {"available": False, "type": type(value).__name__}


def source_context(paper_root, *, include_source=True):
    root = Path(paper_root).resolve()
    paths = ("aspire/sim/cap/envs/tasks/franka/two_arm_handover.py",
        "aspire/sim/cap/envs/simulators/robosuite_handover.py",
        "aspire/sim/cap/integrations/franka/control_reduced.py",
        "aspire/sim/cap/integrations/franka/control_reduced_skill_library.py",
        "aspire/sim/cap/third_party/robosuite/robosuite/environments/manipulation/two_arm_handover.py")
    sources = {}
    for relative in paths:
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            sources[relative] = {"available": False, "reason": "source resolves outside selected checkout"}
            continue
        if not path.is_file():
            sources[relative] = {"available": False, "reason": "source unavailable"}
            continue
        content = path.read_text()
        sources[relative] = {"available": True, "sha256": hashlib.sha256(content.encode()).hexdigest()}
        if include_source:
            sources[relative]["source"] = content
    return {"basis": "world_fact", "authored_controllers": sources}


class OfflineInformation:
    def __init__(self, env, paper_root, robot_reader, ledger, robot_timestamps=None):
        self.env, self.paper_root, self.robot_reader, self.ledger = env, paper_root, robot_reader, ledger
        self.robot_timestamps = robot_timestamps or dict

    def robot_observable(self):
        return {**self.robot_reader(), "observation_provenance": self.robot_timestamps()}

    def world_fact(self, section=None, field=None):
        native = self.env.robosuite_env
        data, model = native.sim.data, native.sim.model
        sections = {"data": data, "model": model, "task": native, "object": getattr(native, "hammer", None)}
        if section is not None or field is not None:
            if section not in sections or not isinstance(field, str) or field.startswith("__"):
                raise ValueError("world_fact requires section=data/model/task/object and a native field name")
            value = getattr(sections[section], field, None)
            if value is None or callable(value):
                return {"available": False, "section": section, "field": field}
            return {"basis": "world_fact", "section": section, "field": field, "value": json_value(value),
                "simulator_step": int(getattr(self.env, "_sim_step_count", 0))}
        state = {name: json_value(getattr(data, name)) for name in (
            "qpos", "qvel", "ctrl", "qacc", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat",
            "qacc_warmstart", "time", "body_xpos", "body_xquat", "geom_xpos", "geom_xmat", "site_xpos",
            "efc_force", "cfrc_ext")
            if hasattr(data, name)}
        geometry = {name: json_value(getattr(model, name)) for name in (
            "body_pos", "body_quat", "body_mass", "body_inertia", "geom_pos", "geom_quat", "geom_size",
            "geom_friction", "geom_type", "geom_bodyid", "jnt_range", "actuator_ctrlrange",
            "body_names", "geom_names", "site_names", "joint_names") if hasattr(model, name)}
        contacts = []
        for contact in list(getattr(data, "contact", []))[:int(getattr(data, "ncon", 0))]:
            contacts.append({name: json_value(getattr(contact, name)) for name in
                ("geom1", "geom2", "dist", "pos", "frame", "friction", "efc_address") if hasattr(contact, name)})
        objects = {}
        for name in ("_hammer_pos", "_hammer_quat", "_handle_xpos"):
            if hasattr(native, name):
                objects[name.lstrip("_")] = json_value(getattr(native, name))
        return {"basis": "world_fact", "simulator_step": int(getattr(self.env, "_sim_step_count", 0)),
            "native_state": state, "geometry": geometry, "objects": objects,
            "task_state": {name: json_value(getattr(native, name)) for name in
                ("height_threshold", "table_offset", "table_full_size", "table_true_size") if hasattr(native, name)},
            "coordinate_frame": "native robosuite world; robot API uses robot0-base",
            "queryable_fields": {section: [name for name in dir(value) if not name.startswith("__")]
                for section, value in sections.items() if value is not None},
            "contacts": contacts, "native_task_completed": bool(self.env.task_completed())}

    def scene_metadata(self):
        path = Path(self.paper_root) / "aspire/sim/cap/integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json"
        return {"basis": "world_fact", "task": "two_arm_handover",
            "controller": json.loads(path.read_text()) if path.is_file() else {"available": False},
            "source_manifest": source_context(self.paper_root, include_source=False)}

    def task_context(self):
        return source_context(self.paper_root)

    def functions(self):
        readers = {"world_fact": self.world_fact, "robot_observable": self.robot_observable,
            "scene_metadata": self.scene_metadata, "task_context": self.task_context}
        def wrap(name, reader):
            def read(*args, **kwargs):
                value = copy.deepcopy(json_value(reader(*args, **kwargs)))
                self.ledger.append({"channel": name, "basis": "robot_observable" if name == "robot_observable" else "world_fact",
                    "simulator_step": int(getattr(self.env, "_sim_step_count", 0)),
                    "sha256": hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()})
                return value
            return read
        return {name: wrap(name, reader) for name, reader in readers.items()}

    def feedback(self):
        robot = self.robot_observable()
        compact = {key: json_value(value) for key, value in robot.items() if key not in {"agentview", "robot0_robotview"}}
        for camera in ("agentview", "robot0_robotview"):
            if camera in robot:
                compact[camera] = {key: json_value(value) for key, value in robot[camera].items() if key != "images"}
                compact[camera]["images"] = {key: {"available": True,
                    "shape": list(getattr(value, "shape", ())),
                    "source": "get_observation()/robot_observable() and recorded camera artifacts"}
                    for key, value in robot[camera].get("images", {}).items()}
        return {"world_fact": self.world_fact(), "robot_observable": compact,
            "scene_metadata": self.scene_metadata(), "task_context": source_context(self.paper_root, include_source=False)}
