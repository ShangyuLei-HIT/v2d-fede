"""Host-only, typed ASPIRE checkpoints; no pickle and no policy restore API.

Identity and controller/RNG bindings are mandatory. Loading an old array-only
checkpoint is deliberately rejected. Physical replay still needs a native
validation receipt; these structural checks alone do not certify continuity.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import random
import textwrap
from pathlib import Path

import numpy as np

FIELDS = ("qpos", "qvel", "ctrl", "qacc", "qfrc_applied", "xfrc_applied",
          "mocap_pos", "mocap_quat", "qacc_warmstart", "time")
SCHEMA = "fede.aspire.checkpoint.v2"
ENTRY_CONTRACT = "host_restore_then_fresh_observation_then_execute_suffix_v2"


def digest(value):
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("object arrays are not checkpoint state")
        return {"array": value.tolist(), "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if value is None or type(value) in (bool, str, int, float):
        return value
    if isinstance(value, (tuple, list)):
        return {"tuple" if isinstance(value, tuple) else "list": [encode(x) for x in value]}
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {"dict": {key: encode(item) for key, item in value.items()}}
    raise TypeError(type(value).__name__)


def decode(value):
    if not isinstance(value, dict):
        return value
    if "array" in value:
        dtype = np.dtype(value["dtype"])
        if dtype.hasobject:
            raise ValueError("object arrays are forbidden")
        return np.asarray(value["array"], dtype=dtype).reshape(value["shape"])
    if "dict" in value:
        return {key: decode(item) for key, item in value["dict"].items()}
    if "tuple" in value:
        return tuple(decode(x) for x in value["tuple"])
    if "list" in value:
        return [decode(x) for x in value["list"]]
    raise ValueError("unknown typed checkpoint value")


def _controllers(env):
    objects = {}
    for index, robot in enumerate(env.robosuite_env.robots):
        composite = getattr(robot, "composite_controller", None)
        if composite is None:
            raise ValueError("pinned robot lacks a composite controller")
        objects[f"robot-{index}/composite"] = composite
        for name, part in composite.part_controllers.items():
            objects[f"robot-{index}/part/{name}"] = part
            interpolator = getattr(part, "interpolator", None)
            if interpolator is not None:
                objects[f"robot-{index}/interpolator/{name}"] = interpolator
        for name, gripper in getattr(robot, "gripper", {}).items():
            objects[f"robot-{index}/gripper/{name}"] = gripper
    return objects


def controller_state(env):
    states = {}
    for path, obj in _controllers(env).items():
        values, excluded = {}, []
        for name, value in vars(obj).items():
            try:
                values[name] = encode(value)
            except TypeError:
                excluded.append({"field": name, "class": type(value).__module__ + "." + type(value).__qualname__})
        layout = {name: encode(getattr(obj, name)) for name in (
            "joints", "dof", "joint_dim", "control_dim", "dim", "ndim", "order",
            "joint_indexes", "_action_split_indexes") if hasattr(obj, name)}
        states[path] = {"class": type(obj).__module__ + "." + type(obj).__qualname__, "layout": layout,
                        "values": values, "nonserialized_references": excluded}
    return states


def _validate_controllers(env, states):
    current = _controllers(env)
    if set(current) != set(states):
        raise ValueError("checkpoint controller topology mismatch")
    for path, saved in states.items():
        obj = current[path]
        if type(obj).__module__ + "." + type(obj).__qualname__ != saved["class"]:
            raise ValueError("checkpoint controller class mismatch")
        for name, value in saved["layout"].items():
            if not hasattr(obj, name) or encode(getattr(obj, name)) != value:
                raise ValueError("checkpoint controller layout mismatch: " + name)
        declared = set(vars(obj))
        # Pinned controllers lazily create caches such as `vels` on their first
        # run. Accept only attributes actually assigned by this bound class or
        # its bases, never an arbitrary field supplied by a checkpoint.
        for cls in type(obj).__mro__:
            try:
                tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
            except (TypeError, OSError):
                continue
            declared.update(node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name) and node.value.id == "self")
        for name, value in saved["values"].items():
            if name not in declared:
                raise ValueError("checkpoint controller field missing: " + name)
            # Dynamic caches legitimately change shape after reset: Panda's
            # current_action expands to two finger targets; torques starts as
            # scalar zero before its first joint-vector command. Restore their
            # recorded typed state after checking the static controller layout.
            decode(value)


def _restore_controllers(env, states):
    _validate_controllers(env, states)
    current = _controllers(env)
    for path, saved in states.items():
        obj = current[path]
        for name, value in saved["values"].items():
            setattr(obj, name, decode(value))


def rng_state(env):
    values = {"python": encode(random.getstate()), "numpy_global": encode(np.random.get_state())}
    for name, owner in (("env", env), ("native", env.robosuite_env)):
        for field, value in vars(owner).items():
            if isinstance(value, np.random.Generator):
                values[name + "/" + field] = {"generator": encode(value.bit_generator.state)}
            elif isinstance(value, np.random.RandomState):
                values[name + "/" + field] = {"random_state": encode(value.get_state())}
    return values


def _restore_rng(env, states):
    random.setstate(decode(states["python"]))
    np.random.set_state(decode(states["numpy_global"]))
    for path, saved in states.items():
        if "/" not in path:
            continue
        name, field = path.split("/", 1)
        owner = env if name == "env" else env.robosuite_env
        value = getattr(owner, field)
        if "generator" in saved:
            value.bit_generator.state = decode(saved["generator"])
        else:
            value.set_state(decode(saved["random_state"]))


def _validate_rng(env, states):
    for path, saved in states.items():
        if "/" not in path:
            continue
        name, field = path.split("/", 1)
        owner = env if name == "env" else env.robosuite_env
        value = getattr(owner, field, None)
        if "generator" in saved:
            state = decode(saved["generator"])
            if not isinstance(value, np.random.Generator) or type(value.bit_generator).__name__ != state["bit_generator"]:
                raise ValueError("checkpoint RNG implementation mismatch")
        elif not isinstance(value, np.random.RandomState):
            raise ValueError("checkpoint RandomState implementation mismatch")


def identity(env, *, task, seed, versions, controller_source, worker_source):
    model = env.robosuite_env.sim.model
    xml = model.get_xml()
    xml = xml.decode() if isinstance(xml, bytes) else xml
    model_arrays = {name: encode(np.asarray(getattr(model, name))) for name in
                    ("body_pos", "body_quat", "geom_pos", "geom_size", "cam_pos", "cam_quat")}
    classes = {key: value["class"] for key, value in controller_state(env).items()}
    return {"task": task, "scene_hash": digest({"seed": seed, "model_xml": xml, "arrays": model_arrays}),
        "model_hash": digest({"model_xml": xml, "arrays": model_arrays}),
        "runtime_hash": digest(versions), "controller_hash": digest({"source": controller_source, "classes": classes}),
        "harness_hash": digest(worker_source), "resume_entry_hash": digest(ENTRY_CONTRACT)}


def _contacts(native):
    data = native.sim.data
    rows = []
    for index in range(int(data.ncon)):
        c = data.contact[index]
        rows.append([int(c.geom1), int(c.geom2), float(c.dist), *np.asarray(c.pos).tolist()])
    return rows


def save_checkpoint(path, env, binding, *, program_hash):
    native = env.robosuite_env
    arrays = {name: np.asarray(getattr(native.sim.data, name)).copy() for name in FIELDS}
    control, rng = controller_state(env), rng_state(env)
    meta = {"schema": SCHEMA, "binding": binding, "program_hash": program_hash,
        "controller_state": control, "controller_state_hash": digest(control),
        "rng_state": rng, "rng_hash": digest(rng), "simulator_step": int(env._sim_step_count),
        "step_count": int(env._step_count), "sim_time": float(native.sim.data.time),
        "gripper_fraction": [float(env._gripper_fraction_0), float(env._gripper_fraction_1)],
        "native_counters": {key: encode(getattr(native, key)) for key in ("timestep", "cur_time", "done") if hasattr(native, key)},
        "contacts": _contacts(native), "continuous_training_status": "requires_native_restore_and_replay_validation"}
    meta["arrays_hash"] = digest({name: encode(value) for name, value in arrays.items()})
    arrays["fede_metadata"] = np.frombuffer(json.dumps(meta, sort_keys=True, allow_nan=False).encode(), dtype=np.uint8)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return meta


def restore_checkpoint(path, env, binding, *, parent_program_hash):
    native = env.robosuite_env
    with np.load(path, allow_pickle=False) as archive:
        if "fede_metadata" not in archive:
            raise ValueError("legacy checkpoint is debug-only; v2 identity required")
        meta = json.loads(archive["fede_metadata"].tobytes())
        if meta.get("schema") != SCHEMA or meta.get("binding") != binding:
            raise ValueError("checkpoint scene/model/runtime/controller/harness/entry identity mismatch")
        if meta.get("program_hash") != parent_program_hash:
            raise ValueError("checkpoint parent source mismatch")
        if meta["controller_state_hash"] != digest(meta["controller_state"]) or meta["rng_hash"] != digest(meta["rng_state"]):
            raise ValueError("checkpoint controller/RNG hash mismatch")
        arrays = {name: np.asarray(archive[name]).copy() for name in FIELDS}
    if digest({name: encode(value) for name, value in arrays.items()}) != meta["arrays_hash"]:
        raise ValueError("checkpoint array hash mismatch")
    # Validate identity, topology and all shapes before changing simulator state.
    _validate_controllers(env, meta["controller_state"])
    _validate_rng(env, meta["rng_state"])
    for name, value in arrays.items():
        if np.asarray(getattr(native.sim.data, name)).shape != value.shape:
            raise ValueError("checkpoint state shape mismatch: " + name)
    for name, value in arrays.items():
        if name == "time":
            native.sim.data.time = float(value)
        else:
            getattr(native.sim.data, name)[...] = value
    env._sim_step_count, env._step_count = meta["simulator_step"], meta["step_count"]
    env._gripper_fraction_0, env._gripper_fraction_1 = meta["gripper_fraction"]
    for key, value in meta["native_counters"].items():
        setattr(native, key, decode(value))
    native.sim.forward()
    # Forward may perturb solver state. Restore exact controller-facing arrays.
    for name in ("ctrl", "qacc_warmstart", "qacc"):
        getattr(native.sim.data, name)[...] = arrays[name]
    _restore_controllers(env, meta["controller_state"])
    _restore_rng(env, meta["rng_state"])
    if not np.allclose(np.asarray(_contacts(native)), np.asarray(meta["contacts"]), rtol=1e-8, atol=1e-9):
        raise ValueError("checkpoint contacts differ after native forward")
    return meta


def fresh_observation(env):
    """Acquire actual restored images/state without advancing native dynamics."""
    data = env.robosuite_env.sim.data
    state = {name: np.asarray(getattr(data, name)).copy() for name in FIELDS}
    tick, sim_time, rng, control = env._sim_step_count, float(data.time), rng_state(env), controller_state(env)
    contacts = _contacts(env.robosuite_env)
    observation = env.get_observation()
    if env._sim_step_count != tick or float(data.time) != sim_time or not np.array_equal(data.qpos, state["qpos"]) or not np.array_equal(data.qvel, state["qvel"]):
        raise ValueError("observation acquisition advanced restored state")
    if not np.allclose(np.asarray(_contacts(env.robosuite_env)), np.asarray(contacts), rtol=1e-8, atol=1e-9):
        raise ValueError("observation acquisition changed restored contacts")
    for name in ("ctrl", "qacc_warmstart", "qacc"):
        getattr(data, name)[...] = state[name]
    _restore_controllers(env, control)
    _restore_rng(env, rng)
    return observation, {"recorded_at_step": tick, "rgb_observed_step": tick,
        "depth_observed_step": tick, "robot_state_observed_step": tick,
        "sim_time": sim_time, "state_and_contacts_match": True,
        "controller_state_hash": digest(controller_state(env)), "rng_hash": digest(rng_state(env))}
