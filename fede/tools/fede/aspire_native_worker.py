"""One isolated FEDE program on ASPIRE's pinned paper TwoArmHandover environment.

The simulator, controller, perception/IK clients and native success predicate come
from the paper checkout. Only the execution namespace and evidence recording are
owned here. Offline generation has read-only world and robot information channels;
the explicit online profile retains robot-only observations.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from fede_runtime.permissions import information_access
from tools.fede.aspire_information import OFFLINE_CONTRACT, OfflineInformation
from tools.fede.aspire_service_protocol import (
    GRASPING_PUBLIC_CONTRACT,
    check_unavailable_tool_references,
    configure_worker_tools,
    guard_public_functions,
)

PAPER_ROOT = ROOT / "renference/code/ASPIRE-paper"
PAPER_COMMIT = "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282"
ROBOSUITE_COMMIT = "97292732ed909ac3ae116579fb768607034a4dbd"
API_NAME = "FrankaControlApiReducedSkillLibraryBimanualHandover"
PUBLIC_FUNCTIONS = (
    "get_observation", "point_prompt_molmo", "segment_sam3_text_prompt",
    "segment_sam3_point_prompt", "plan_grasp", "get_oriented_bounding_box_from_3d_points",
    "solve_ik_arm0", "solve_ik_arm1", "move_to_joints_both", "move_to_joints_arm0",
    "move_to_joints_arm1", "open_gripper_arm0", "close_gripper_arm0",
    "open_gripper_arm1", "close_gripper_arm1", "rotation_matrix_to_quaternion",
    "decompose_transform", "depth_to_point_cloud", "mask_to_world_points",
    "pixel_to_world_point", "transform_points", "interpolate_segment", "normalize_vector",
    "select_top_down_grasp",
)
PUBLIC_STATE_KEYS = frozenset({
    "robot0_joint_pos", "robot1_joint_pos", "robot0_joint_vel", "robot1_joint_vel",
    "robot0_gripper_qpos", "robot1_gripper_qpos", "robot0_gripper_qvel", "robot1_gripper_qvel",
    "robot0_cartesian_pos", "robot1_cartesian_pos",
})
REMOTE_FUNCTIONS = frozenset({
    "point_prompt_molmo", "segment_sam3_text_prompt", "segment_sam3_point_prompt",
    "plan_grasp", "solve_ik_arm0", "solve_ik_arm1",
})

# MuJoCo qpos/qvel alone are insufficient for a continuation checkpoint: the
# controller command, external/mocap forces, simulation time and warm-start
# state can affect the next native action. Restore remains host-owned; the
# offline profile may inspect defensive copies through world_fact().
CHECKPOINT_DATA_FIELDS = (
    "qpos", "qvel", "ctrl", "qacc", "qfrc_applied", "xfrc_applied",
    "mocap_pos", "mocap_quat", "qacc_warmstart", "time",
)


def segmentation_endpoint(value: str) -> str:
    """Accept only a loopback service root, without credentials or redirects."""
    if not isinstance(value, str):
        raise ValueError("segmentation_service_url must be a loopback HTTP service root")  # noqa: TRY004 - wire contract
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("segmentation_service_url must be a loopback HTTP service root")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid segmentation service port") from exc
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("invalid segmentation service port")
    return value.rstrip("/")


def configure_segmentation_service(request: dict, *, module=None, requester=None) -> dict:
    """Bind an explicit adapter before the upstream API constructs its clients.

    No pinned source is edited. Explicit selection must produce auditable
    metadata; failure never falls back to the old default service.
    """
    endpoint = segmentation_endpoint(request["segmentation_service_url"])
    if module is None:
        from aspire.sim.cap.integrations.vision import sam3 as module
    if requester is None:
        import requests
        requester = requests.get
    module.SERVICE_URL = endpoint
    response = requester(endpoint + "/metadata", timeout=5., allow_redirects=False)
    if not 200 <= response.status_code < 300:
        raise RuntimeError("selected segmentation adapter metadata request failed: HTTP " + str(response.status_code))
    metadata = response.json()
    if not isinstance(metadata, dict):
        raise ValueError("selected segmentation adapter metadata must be an object")  # noqa: TRY004 - wire contract
    encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    metadata_hash = "sha256:" + hashlib.sha256(encoded).hexdigest()
    if request.get("segmentation_metadata_hash", metadata_hash) != metadata_hash:
        raise ValueError("selected segmentation adapter metadata hash changed")
    return {"service_url": module.SERVICE_URL, "metadata_sha256": metadata_hash, "metadata": metadata,
            "metadata_status": "verified", "adapter_sha256": metadata.get("adapter_sha256"),
            "pinned_upstream_source_modified": False, "fallback_used": False}


def is_transport_error(error: BaseException) -> bool:
    """Recognize connection/timeouts by type, including wrapped causes, never text."""
    pending, seen = [error], set()
    while pending:
        candidate = pending.pop()
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if isinstance(candidate, (ConnectionError, TimeoutError)):
            return True
        for kind in type(candidate).__mro__:
            module = kind.__module__.split(".")[0]
            if module == "requests" and kind.__name__ in {"ConnectionError", "Timeout"}:
                return True
            if module in {"httpx", "httpx2", "httpcore", "httpcore2"} and kind.__name__ in {
                "NetworkError", "ConnectError", "ReadError", "WriteError", "CloseError",
                "TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
                "PoolTimeout", "RemoteProtocolError",
            }:
                return True
        pending.extend(cause for cause in (candidate.__cause__, candidate.__context__)
                       if cause is not None)
    return False


@contextlib.contextmanager
def monitor_remote_transport(failures: list):
    """Observe requests without changing retries, including SAM3's swallowed errors.

    The original SAM3 client turns terminal connection errors into an empty mask
    list. Observing the request boundary preserves that API behavior while keeping
    an absent service out of the policy-failure denominator. A recovered retry
    clears its earlier error. Terminal HTTP 5xx also indicates a service failure;
    client-input HTTP errors and valid empty detections remain policy outcomes.
    """
    requests = sys.modules.get("requests")
    if requests is None:
        yield
        return
    original = requests.Session.request
    unresolved = {}

    def observed(session, method, url, *args, **kwargs):
        key = (str(method).upper(), str(url))
        try:
            response = original(session, method, url, *args, **kwargs)
        except Exception as exc:
            if is_transport_error(exc):
                unresolved[key] = {"type": type(exc).__name__, "message": str(exc),
                                   "method": key[0], "url": key[1]}
            raise
        else:
            if 500 <= response.status_code < 600:
                unresolved[key] = {"type": "HTTPServiceError",
                                   "message": f"Remote service returned HTTP {response.status_code}",
                                   "http_status": response.status_code,
                                   "method": key[0], "url": key[1]}
            else:
                unresolved.pop(key, None)
            return response

    requests.Session.request = observed
    try:
        yield
    finally:
        requests.Session.request = original
        failures.extend(unresolved.values())


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_artifact_manifest(output: Path) -> None:
    """Hash closed worker artifacts; parent process logs finalize after child exit."""
    output = output.resolve()
    external_logs = {output / "launcher.log", output / "outer.log"}
    for descriptor in (1, 2):
        descriptor_path = Path(f"/proc/self/fd/{descriptor}")
        if descriptor_path.is_symlink():
            external_logs.add(descriptor_path.resolve())
    artifacts, excluded = [], []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        if path.resolve() in external_logs:
            excluded.append({"path": str(path.relative_to(output)),
                             "reason": "parent-owned log may be written until subprocess exit"})
            continue
        artifacts.append({"path": str(path.relative_to(output)), "size_bytes": path.stat().st_size,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    write_json(output / "artifact_manifest.json", {"schema": "fede.aspire.artifacts.v1",
                                                  "files": artifacts, "excluded": excluded})


def git_identity(path: Path) -> dict:
    def run(*args):
        proc = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None
    return {"path": str(path), "commit": run("rev-parse", "HEAD"),
            "status": run("status", "--short"),
            "tracked_changes": run("diff", "--name-only", "HEAD")}


def validate_request(request: dict) -> dict:
    if request.get("task", "two_arm_handover") != "two_arm_handover":
        raise ValueError("this worker only supports the selected two_arm_handover experiment")
    seed = request.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if request.get("max_steps", 5000) != 5000:
        raise ValueError("the pinned paper horizon is 5000; overrides invalidate this protocol")
    if type(request.get("record_native_stream", False)) is not bool:
        raise ValueError("record_native_stream must be boolean")
    stride = request.get("recorder_rgb_stride_env_steps", 10)
    if type(stride) is not int or not 1 <= stride <= 1000:
        raise ValueError("recorder RGB stride must be 1..1000 environment steps")
    from tools.fede.aspire_actuator_fault import validate_fault_request
    validate_fault_request(request)
    source = request.get("source")
    if source is None and request.get("program_path"):
        source = Path(request["program_path"]).read_text()
    if not request.get("probe", False) and (not isinstance(source, str) or not source.strip()):
        raise ValueError("source or program_path is required unless probe=true")
    resume_from = request.get("resume_from")
    if resume_from is not None:
        resume_from = str(Path(resume_from).resolve())
        if not Path(resume_from).is_file() or Path(resume_from).suffix != ".npz":
            raise ValueError("resume_from must be an existing checkpoint npz")
        parent_hash = request.get("resume_parent_program_sha256")
        if not isinstance(parent_hash, str) or len(parent_hash) != 71 or not parent_hash.startswith("sha256:") or any(c not in "0123456789abcdef" for c in parent_hash[7:]):
            raise ValueError("resume requires the exact parent program sha256")
    access = information_access(agent_profile=request.get("agent_profile"),
        program_privilege=request.get("program_privilege"), prompt_privilege=request.get("prompt_privilege"))
    if request.get("segmentation_service_url") is not None:
        request = {**request, "segmentation_service_url": segmentation_endpoint(request["segmentation_service_url"])}
    elif request.get("segmentation_metadata_hash") is not None:
        raise ValueError("segmentation_metadata_hash requires an explicit segmentation_service_url")
    for key in ("agent_bundle_hash", "program_bundle_hash", "case_hash", "protocol_hash", "budget_hash"):
        value = request.get(key)
        if value is not None and (not isinstance(value, str) or len(value) != 71
                or not value.startswith("sha256:") or any(c not in "0123456789abcdef" for c in value[7:])):
            raise ValueError("invalid frozen execution identity: " + key)
    return {**request, **{k: access[k] for k in ("agent_profile", "program_privilege", "prompt_privilege")},
            "information_access": access, "task": "two_arm_handover", "source": source or "", "max_steps": 5000,
            "resume_from": resume_from}


def numeric_capability_contract() -> dict[str, frozenset[str]]:
    """Read the shared literal capability lists without importing/executing code."""
    tree = ast.parse((ROOT / "src/fede_runtime/numeric_policy.py").read_text())
    names = {"NUMPY_FUNCTIONS", "NUMPY_TYPES", "NUMPY_CONSTANTS", "LINALG_FUNCTIONS",
             "ARRAY_METHODS", "ARRAY_PROPERTIES", "DTYPE_PROPERTIES"}
    contract = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        if not isinstance(node.value.func, ast.Name) or node.value.func.id != "frozenset":
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                contract[target.id] = frozenset(ast.literal_eval(node.value.args[0]))
    if set(contract) != names:
        raise RuntimeError("numeric capability declaration changed; audit the static reader")
    return contract


def public_contract_documentation() -> str:
    """Implementation-derived API facts, without task examples or solution code."""
    contract = numeric_capability_contract()
    numeric = "\n".join(f"{name}: {', '.join(sorted(values))}"
                        for name, values in contract.items())
    return (
        "Coordinate and observation contract (paper checkout 7ba73d3):\n"
        "Both solve_ik_arm0 and solve_ik_arm1 accept position in meters and a unit WXYZ "
        "quaternion in robot0-base coordinates. Arm1 converts to its own base internally. "
        "The wrapper applies p_hand = p_input + R(quaternion) @ [0, 0, -0.107] before "
        "solving for panda_hand; do not apply that offset a second time. R maps local "
        "axes to the input coordinate frame. IK returns seven joint values, not an "
        "arrival or grasp-success flag. Sources: control_reduced.py:61,649-673; "
        "common.py:36-55,69-106,351-386 (aspire/sim/cap/integrations/franka/).\n"
        "Both robot0/1_cartesian_pos are XYZ,WXYZ,gripper fraction in robot0-base. "
        "The reported pose is the corrected end-effector link pose: T_base0^-1 @ "
        "T_eef @ SE3(Rz(pi/2), [0,0,-0.107]). It is not the unoffset target point "
        "accepted by solve_ik. Do not equate the reported XYZ directly with that "
        "target or with table height. Source: envs/simulators/robosuite_handover.py:574-624.\n"
        "RGB and metric depth returned by one get_observation are pixel-aligned "
        "and already vertically flipped together. pose_mat transforms camera points "
        "into robot0-base, even where helper docstrings call this 'world'. Use depth "
        "in meters, pixel (u,v)=(column,row), and pose_mat once; do not invert or "
        "flip them again. Negative base-frame z is valid below the base origin. "
        "Sources: envs/simulators/robosuite_handover.py:506-561; "
        "integrations/franka/control_reduced_skill_library.py:144-218.\n"
        "OBB center and R share the input point-cloud frame. Column R[:,i] is the "
        "local axis corresponding to full length extent[i]; a local point maps to "
        "center + R @ local_point. Axis signs do not label semantic object parts. "
        "Sources: integrations/franka/common.py:324-343; "
        "utils/visualization_utils.py:116-126.\n"
        "Segmentation returns every service candidate with its score; the 0.05 "
        "threshold in the public wrapper controls only its visualization. A "
        "nonempty list is not evidence that every candidate is a valid instance. "
        "Source: integrations/franka/control_reduced.py:280-318.\n"
        "Observation timing: arrays returned by get_observation are snapshots. "
        "Actions do not update an earlier observation variable. Recorder images "
        "reuse native renders and can be older than the most recent movement; "
        "public_feedback.observation_steps records separate RGB/depth/robot-state "
        "steps. The recorder adds no observations or physics steps. A program "
        "needing current RGB-D or proprioception must call get_observation itself. "
        "Source: tools/fede/aspire_native_worker.py public_observation, snapshot, "
        "recorded_step and observe_public.\n\n"
        + GRASPING_PUBLIC_CONTRACT + "\n\n"
        "Exact numeric capability names (src/fede_runtime/numeric_policy.py):\n"
        + numeric + "\nUse np.linalg.<LINALG_FUNCTIONS>; other np names consist only "
        "of NUMPY_FUNCTIONS, NUMPY_TYPES, NUMPY_CONSTANTS and linalg. Array/dtype "
        "attributes are limited to the lists above. The ordinary placeholder "
        "variable '_' is allowed; other underscore-prefixed names and all "
        "underscore-prefixed attributes are forbidden.\n\n"
    )


def public_api_documentation(paper_root: Path = PAPER_ROOT, *, agent_profile="online_runtime") -> str:
    """Extract public signatures/docs without importing models or solution examples."""
    methods = {}
    for filename in ("control_reduced.py", "control_reduced_skill_library.py"):
        path = paper_root / "aspire/sim/cap/integrations/franka" / filename
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, ast.FunctionDef) and method.name in PUBLIC_FUNCTIONS:
                        args = ast.unparse(method.args)
                        if args.startswith("self, "):
                            args = args[6:]
                        elif args == "self":
                            args = ""
                        documentation = (GRASPING_PUBLIC_CONTRACT if method.name == "plan_grasp"
                                         else ast.get_docstring(method) or "")
                        methods[method.name] = f"{method.name}({args})\n{documentation}"
    observation_note = (
        "get_observation additionally exposes robot0/1_joint_pos, robot0/1_gripper_qpos, "
        "robot0/1_cartesian_pos (XYZ,WXYZ,gripper fraction), and agentview aliases robot0_robotview. "
        "The worker removes all native object poses, object-state and segmentation IDs. "
        "Only RGB-D, camera calibration and robot proprioception are available. "
        "Use import numpy as np; only numeric NumPy functions are available. "
        "Never access env, APIS, native simulator state, files, attributes beginning with underscore, "
        "or native task/reward predicates.\n\n"
    )
    if agent_profile == "offline_data_engine":
        observation_note = OFFLINE_CONTRACT + "\nget_observation retains the robot-observable channel; exact facts are separate.\n"
    return (observation_note + public_contract_documentation()
            + "\n\n".join(methods[name] for name in PUBLIC_FUNCTIONS if name in methods))


class PublicProgramGate(ast.NodeVisitor):
    """Reject host access before executing on a capability-only namespace."""
    forbidden_names = frozenset({"env", "APIS", "INPUTS", "globals", "locals", "vars",
                                "getattr", "setattr", "delattr", "eval", "exec", "compile",
                                "open", "input", "breakpoint", "help", "dir", "memoryview"})
    forbidden_nodes = (ast.ClassDef, ast.With, ast.AsyncFunctionDef, ast.Await,
                       ast.Global, ast.Nonlocal, ast.Delete, ast.ImportFrom)

    def __init__(self, numpy_aliases):
        self.numpy_aliases = numpy_aliases
        contract = numeric_capability_contract()
        self.numpy_names = (contract["NUMPY_FUNCTIONS"] | contract["NUMPY_TYPES"]
                            | contract["NUMPY_CONSTANTS"] | {"linalg"})
        self.linalg_names = contract["LINALG_FUNCTIONS"]

    def generic_visit(self, node):
        if isinstance(node, self.forbidden_nodes):
            raise ValueError(f"{type(node).__name__} is outside the public program contract")  # noqa: TRY004 -- invalid source contract
        super().generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name not in {"numpy", "math"}:
                raise ValueError("only numpy and math imports are permitted")
            if alias.asname and alias.asname.startswith("_"):
                raise ValueError("private aliases are forbidden")

    def visit_Name(self, node):
        if (node.id.startswith("_") and node.id != "_") or node.id in self.forbidden_names:
            raise ValueError(f"name {node.id!r} is outside the public program contract")

    def visit_arg(self, node):
        if (node.arg.startswith("_") and node.arg != "_") or node.arg in self.forbidden_names:
            raise ValueError(f"argument {node.arg!r} is outside the public program contract")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name.startswith("_") or node.name in self.forbidden_names:
            raise ValueError(f"function {node.name!r} is outside the public program contract")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.name and ((node.name.startswith("_") and node.name != "_")
                          or node.name in self.forbidden_names):
            raise ValueError(f"exception alias {node.name!r} is outside the public program contract")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if (node.attr.startswith("_") or node.attr in {"format", "format_map"}
                or isinstance(node.ctx, (ast.Store, ast.Del))):
            raise ValueError("private attribute access and attribute writes are forbidden")
        if (isinstance(node.value, ast.Name) and node.value.id in self.numpy_aliases
                and node.attr not in self.numpy_names):
            raise AttributeError(f"numeric capability {node.value.id}.{node.attr} is not allowed "
                                 f"(static check, line {node.lineno})")
        if (isinstance(node.value, ast.Attribute) and node.value.attr == "linalg"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in self.numpy_aliases and node.attr not in self.linalg_names):
            raise AttributeError(f"numeric capability linalg.{node.attr} is not allowed "
                                 f"(static check, line {node.lineno})")
        self.generic_visit(node)


def check_source(source: str) -> ast.Module:
    """Pure AST preflight; never execute policy or import simulator/model modules.

    SyntaxError identifies malformed Python, ValueError a language/host boundary
    violation, and AttributeError an unsupported literal NumPy capability.
    Dynamic receiver types/aliases remain checked by the runtime numeric guard.
    """
    tree = ast.parse(source)
    numpy_aliases = {"np"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            numpy_aliases.update(alias.asname or alias.name for alias in node.names
                                 if alias.name == "numpy")
    PublicProgramGate(numpy_aliases).visit(tree)
    return tree


def public_observation(observation: dict) -> dict:
    """Drop object poses, object-state, segmentation IDs, reward and native state."""
    result = {key: value.copy() for key, value in observation.items() if key in PUBLIC_STATE_KEYS}
    for name in ("agentview", "robot0_robotview"):
        camera = observation.get(name)
        if not isinstance(camera, dict):
            continue
        result[name] = {key: camera[key].copy() for key in ("intrinsics", "pose", "pose_mat")
                        if key in camera}
        result[name]["images"] = {key: value.copy() for key, value in camera.get("images", {}).items()
                                  if key in {"rgb", "depth"}}
    return result


def summarize(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        if value.size <= 32 and value.dtype.kind in "buif":
            return value.tolist()
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): summarize(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [summarize(v) for v in value]
    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    return {"type": type(value).__name__}


def summarize_grasp_result(value):
    """Record bounded paired public proposals without changing the tool return."""
    import numpy as np

    result = {
        "schema": "fede.aspire.public_grasp_candidates.v1",
        "status": "invalid_result", "top_k_limit": 5,
        "selection": "descending_finite_score_then_original_index; nonfinite_scores_last",
        "candidates": [], "summarized_count": 0,
        "result_semantics": (
            "Public plan_grasp gripper-pose proposals in the input camera frame after the public wrapper transform. "
            "Scores and poses are not object-pose truth, contact/grasp confirmation, IK-reference compatibility, "
            "collision clearance or task success. This summary does not change the returned tuple."),
    }
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        result["invalid_reason"] = "expected_paired_poses_and_scores"
        return result
    try:
        poses, scores = np.asarray(value[0]), np.asarray(value[1])
    except (TypeError, ValueError):
        result["invalid_reason"] = "poses_or_scores_are_not_array_like"
        return result
    result.update(poses_shape=list(poses.shape), scores_shape=list(scores.shape),
                  poses_dtype=str(poses.dtype), scores_dtype=str(scores.dtype))
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or scores.ndim != 1
            or poses.shape[0] != scores.shape[0] or poses.dtype.kind not in "buif"
            or scores.dtype.kind not in "buif"):
        result["invalid_reason"] = "expected_numeric_Nx4x4_poses_and_matching_N_scores"
        return result
    count = len(scores)
    finite_scores = np.isfinite(scores)
    finite_poses = np.isfinite(poses).all(axis=(1, 2))
    order = sorted(range(count), key=lambda index: (
        not bool(finite_scores[index]), -float(scores[index]) if finite_scores[index] else 0.0, index))[:5]

    def number(item):
        item = float(item)
        return item if np.isfinite(item) else {"nonfinite_number": str(item)}

    result["candidates"] = [{
        "index": index, "pose": [[number(item) for item in row] for row in poses[index]],
        "score": number(scores[index]), "finite_pose": bool(finite_poses[index]),
        "finite_score": bool(finite_scores[index]),
    } for index in order]
    result.update(status="ok" if count else "empty", total_count=count,
                  summarized_count=len(order), omitted_count=count - len(order),
                  invalid_candidate_count=int(np.count_nonzero(~(finite_scores & finite_poses))))
    return result


def execute_public(source: str, functions: dict) -> dict:
    """Use FEDE's existing numeric capability guards, never raw NumPy or env."""
    check_source(source)
    sys.path.insert(0, str(ROOT / "src"))
    import math

    from fede_runtime.safe_numpy import (
        compile_numeric_guarded,
        numeric_getattr,
        safe_numpy_namespace,
    )
    numeric = safe_numpy_namespace()

    def public_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and not fromlist and name in {"numpy", "math"}:
            return numeric if name == "numpy" else math
        raise ImportError("only numpy and math imports are permitted")

    builtins = {name: getattr(__import__("builtins"), name) for name in (
        "Exception", "ValueError", "TypeError", "RuntimeError", "AssertionError",
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
        "list", "max", "min", "print", "range", "reversed", "round", "set", "sorted",
        "str", "sum", "tuple", "zip", "isinstance")}
    builtins["__import__"] = public_import
    def guarded_getattr(value, name):
        # str.format traverses attributes inside a string, outside the AST gate.
        if name in {"format", "format_map"}:
            raise AttributeError("use f-strings; attribute-traversing format strings are forbidden")
        return numeric_getattr(value, name)

    namespace = {"__builtins__": builtins, "_fede_numeric_getattr": guarded_getattr,
                 "np": numeric, **functions}
    output, errors = io.StringIO(), io.StringIO()
    ok, error, transport_error = True, None, False
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
        try:
            code = compile_numeric_guarded(SimpleNamespace(source=source), "aspire-paper")
            exec(code, namespace, namespace)  # noqa: S102 -- AST and numeric capability guarded, subprocess owned
        except Exception as exc:  # noqa: BLE001 -- preserve arbitrary policy failure evidence
            ok = False
            error = {"type": type(exc).__name__, "message": str(exc)}
            transport_error = is_transport_error(exc)
            traceback.print_exc()
    return {"program_ok": ok, "stdout": output.getvalue(), "stderr": errors.getvalue(),
            "error": error, "transport_error": transport_error}


def run_attempt(request: dict, output: Path) -> dict:
    request = validate_request(request)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("request.json", "result.json", "program.py")):
        raise FileExistsError("attempt directory is already used; preserve it and choose a new one")
    write_json(output / "request.json", request)
    (output / "program.py").write_text(request["source"])
    (output / "host").mkdir()
    (output / "media").mkdir()
    started = time.monotonic()
    result = {"schema": "fede.aspire.paper-attempt.v1", "task": request["task"],
              **{k: request[k] for k in ("agent_profile", "program_privilege", "prompt_privilege", "information_access")},
              **{key: request[key] for key in ("agent_bundle_hash", "program_bundle_hash", "case_hash", "protocol_hash", "budget_hash", "physical_episode_id", "execution_role") if key in request},
              "seed": request["seed"], "native_success": None, "program_ok": False,
              "execution_complete": False, "initial_state_hash": None,
              "program_hash": "sha256:" + hashlib.sha256(request["source"].encode()).hexdigest(),
              "probe": bool(request.get("probe", False)), "status": "infrastructure_error"}
    feedback = {"stdout": "", "stderr": "", "error": None, "calls": [], "images": {},
                "observations": {}, "observation_steps": {}}
    env = None
    writer = None
    native_steps = None
    video_frames = []
    checking_source = False
    information = None
    native_recorder = None
    privileged_access = []
    previous_cwd = Path.cwd()
    try:
        unavailable = configure_worker_tools(request, os.environ)
        if request["source"]:
            checking_source = True
            check_source(request["source"])
            check_unavailable_tool_references(request["source"], unavailable)
            checking_source = False
        paper_root = Path(request.get("aspire_root", PAPER_ROOT)).resolve()
        # Upstream perception helpers write relative debug images. Keep every
        # such file with this immutable attempt rather than the workspace cwd.
        os.chdir(output)
        (output / "public_api.txt").write_text(public_api_documentation(paper_root, agent_profile=request["agent_profile"]))
        suite_root = paper_root / "aspire/sim/cap/third_party/robosuite"
        cgn_root = paper_root / "aspire/sim/cap/third_party/contact_graspnet_pytorch"
        identities = {"aspire": git_identity(paper_root), "robosuite": git_identity(suite_root),
                      "contact_graspnet": git_identity(cgn_root) if cgn_root.exists() else None}
        if identities["aspire"]["commit"] != PAPER_COMMIT:
            raise ValueError("paper checkout must be pinned to 7ba73d3")
        if identities["robosuite"]["commit"] != ROBOSUITE_COMMIT:
            raise ValueError("robosuite checkout does not match the paper pin")
        dirty_paper = set((identities["aspire"].get("tracked_changes") or "").splitlines())
        # The official Contact-GraspNet checkout requires the repository's
        # pinned three-file compatibility patch. It is a perception adapter
        # change, not a change to the ASPIRE API or Robosuite simulator.
        allowed_perception_dirty = {"aspire/sim/cap/third_party/contact_graspnet_pytorch"}
        for relative, pin in (("aspire/sim/cap/third_party/curobo", "d64c4b005459db10c5dd867d8b30a87d5bda9bdb"),
            ("aspire/sim/cap/third_party/libero_dependencies/robosuite", "a498b087d4bc5a3981e3d27030d09bc537a537f3"),
            ("aspire/sim/cap/third_party/LIBERO-PRO", "47aaa8038930bcdc84ab9ea2867e2ffc8039ab4a"),
            ("aspire/sim/cap/third_party/b1k", "272ec5ca9936453c4a8fd335c4dfba61245e33ca")):
            entry = paper_root / relative
            entry_identity = git_identity(entry) if entry.is_symlink() else {}
            if entry_identity.get("commit") == pin and not entry_identity.get("tracked_changes"):
                allowed_perception_dirty.add(relative)
        if (dirty_paper - allowed_perception_dirty
                or identities["robosuite"].get("tracked_changes")):
            raise ValueError("paper API/simulator sources must be unmodified at their pinned commits")
        sys.path[:0] = [str(paper_root), str(suite_root)]
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.setdefault("EGL_PLATFORM", "device")
        import imageio.v2 as imageio
        import numpy as np
        segmentation = (configure_segmentation_service(request) if request.get("segmentation_service_url") else
            {"service_url": "http://127.0.0.1:8114", "metadata_status": "pinned_default_not_queried",
             "metadata_sha256": None, "pinned_upstream_source_modified": False, "fallback_used": False})
        result["segmentation_service"] = segmentation
        write_json(output / "segmentation_service.json", segmentation)
        from aspire.sim.cap.envs.simulators.robosuite_handover import RobosuiteHandoverEnv
        random.seed(request["seed"])
        np.random.seed(request["seed"])
        versions = {}
        for name in ("numpy", "mujoco", "robosuite", "scipy", "imageio", "viser",
                     "robot-descriptions", "yourdfpy", "open3d", "jax", "jaxlib",
                     "pyroki", "jaxls", "mink"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        write_json(output / "versions.json", {**identities, "packages": versions,
            "python": sys.version, "executable": sys.executable,
            "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "protocol": {"horizon": 5000, "camera_width": 512, "camera_height": 512,
                         "api": API_NAME, "renderer": "egl", "native_grader_unchanged": True},
            "information_access": request["information_access"],
            "segmentation_service": segmentation,
            "differences": [
                "privileged=True,enable_render=True selects the upstream headless RGB-D branch",
                "get_observation retains separate robot-only RGB-D/proprioception",
                "offline_data_engine additionally exposes audited read-only world/scene/task channels; online_runtime does not",
                "pass-through request monitoring distinguishes connection and HTTP 5xx service failures from empty detections"]})
        controller = paper_root / "aspire/sim/cap/integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json"
        env = RobosuiteHandoverEnv(controller_cfg=str(controller), max_steps=5000,
                                   seed=request["seed"], privileged=True, enable_render=True)
        observation, _ = env.reset(seed=request["seed"])
        native = env.robosuite_env
        from tools.fede import aspire_checkpoint
        fault_adapter = None
        if request.get("challenge_actuator_fault"):
            from tools.fede.aspire_actuator_fault import ChallengeActuatorFault
            fault_adapter = ChallengeActuatorFault(request, env)
        checkpoint_binding = aspire_checkpoint.identity(env, task=request["task"], seed=request["seed"],
            versions={"sources": identities, "packages": versions, "python": sys.version},
            controller_source=controller.read_text(),
            worker_source=Path(__file__).read_text() + Path(aspire_checkpoint.__file__).read_text()
                + ((ROOT / "tools/fede/aspire_recorder.py").read_text() if request.get("record_native_stream") else "")
                + ((ROOT / "tools/fede/aspire_actuator_fault.py").read_text() + json.dumps(request["challenge_actuator_fault"], sort_keys=True)
                   if fault_adapter is not None else ""))
        resume_from = request.get("resume_from")
        if resume_from:
            # Host branch facility; generated code has no reset/restore action.
            restored = aspire_checkpoint.restore_checkpoint(resume_from, env, checkpoint_binding,
                parent_program_hash=request["resume_parent_program_sha256"])
            observation, freshness = aspire_checkpoint.fresh_observation(env)
            result.update(resume_from=str(Path(resume_from).resolve()),
                resume_checkpoint_sha256=hashlib.sha256(Path(resume_from).read_bytes()).hexdigest(),
                recovery_mode="checkpoint_branch", recovery_fork_tick=restored["simulator_step"],
                recovery_initial_observation=freshness,
                checkpoint_validation_scope="structural_restore_only_native_replay_still_required")
        initial_observed_step = int(env._sim_step_count)
        state = {name: np.array(getattr(native.sim.data, name), copy=True)
                 for name in ("qpos", "qvel")}
        state.update({name: np.array(getattr(native.sim.model, name), copy=True)
                      for name in ("body_pos", "body_quat", "geom_pos", "geom_size")})
        np.savez_compressed(output / "host/initial_state.npz", **state)
        digest = hashlib.sha256()
        for name, value in sorted(state.items()):
            digest.update(name.encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
        result["initial_state_hash"] = "sha256:" + digest.hexdigest()
        cached_public = public_observation(observation)
        rgb_observed_step = initial_observed_step
        depth_observed_step = initial_observed_step
        state_observed_step = initial_observed_step
        if request.get("record_native_stream"):
            from tools.fede.aspire_recorder import AspireNativeRecorder
            native_recorder = AspireNativeRecorder(output, env, controller,
                rgb_stride=request.get("recorder_rgb_stride_env_steps", 10))
            native_recorder.observe(cached_public, rgb_tick=rgb_observed_step,
                state_tick=state_observed_step, consumed=False, source="reset_robot_camera")
        if request["agent_profile"] == "offline_data_engine":
            information = OfflineInformation(env, paper_root, lambda: public_observation(cached_public), privileged_access,
                robot_timestamps=lambda: {"recorded_at_step": int(env._sim_step_count),
                    "rgb_observed_step": rgb_observed_step, "depth_observed_step": depth_observed_step,
                    "robot_state_observed_step": state_observed_step})

        def snapshot(label):
            # Evidence must not call get_observation(): the upstream method calls
            # sim.forward(), which can change solver warm-start state. Copy only
            # observations already produced by reset, explicit policy calls, or
            # native rendering. The timestamps make stale views explicit.
            public = public_observation(cached_public)
            rgb = public["agentview"]["images"]["rgb"]
            path = output / "media" / f"{label}.png"
            imageio.imwrite(path, rgb)
            if writer is not None:
                writer.append_data(rgb)
                video_frames.append({"frame": len(video_frames), "label": label,
                                     "simulator_step": int(env._sim_step_count),
                                     "rgb_observed_step": rgb_observed_step})
            feedback["images"][label] = str(path)
            feedback["observations"][label] = summarize(public)
            feedback["observation_steps"][label] = {
                "recorded_at_step": int(env._sim_step_count),
                "rgb_observed_step": rgb_observed_step,
                "depth_observed_step": depth_observed_step,
                "robot_state_observed_step": state_observed_step,
            }
            write_json(output / "media" / f"{label}.json", summarize(public))
            return public

        snapshot("before")
        if request.get("capture_videos", True):
            writer = imageio.get_writer(output / "media/agentview.mp4", fps=20,
                                        codec="libx264", macro_block_size=None)
            writer.append_data(observation["agentview"]["images"]["rgb"])
            video_frames.append({"frame": 0, "label": "before", "simulator_step": initial_observed_step,
                                 "rgb_observed_step": initial_observed_step})
        native_steps = (output / "host/trajectory.jsonl").open("w")
        original_step = native.step
        ticks = 0

        def recorded_step(action, *args, **kwargs):
            nonlocal ticks, rgb_observed_step
            fault = None
            if fault_adapter is not None:
                action, fault = fault_adapter.apply(action, initial_observed_step + ticks)
            pending = native_recorder.before_step(action) if native_recorder is not None else None
            if pending is not None and fault is not None:
                pending["fault_injection"] = fault
            try:
                outcome = original_step(action, *args, **kwargs)
            except BaseException as exc:
                if native_recorder is not None:
                    native_recorder.failed_step(pending, exc)
                raise
            ticks += 1
            absolute_tick = initial_observed_step + ticks
            native_steps.write(json.dumps({"step": ticks, "simulator_step": absolute_tick,
                "action": np.asarray(action).tolist(),
                "qpos": np.asarray(native.sim.data.qpos).tolist(),
                "qvel": np.asarray(native.sim.data.qvel).tolist()}) + "\n")
            native_steps.flush()
            if native_recorder is not None:
                try:
                    native_recorder.after_step(pending, outcome)
                except BaseException as exc:
                    native_recorder.failed_step(pending, exc)
                    raise
            if not kwargs.get("skip_render_images", False):
                rgb = outcome[0].get("agentview_image")
                if rgb is not None:
                    rgb_observed_step = absolute_tick
                    for name in ("agentview", "robot0_robotview"):
                        cached_public[name]["images"]["rgb"] = np.array(rgb[::-1], copy=True)
                    if writer is not None:
                        writer.append_data(rgb[::-1])
                        video_frames.append({"frame": len(video_frames), "label": "native_rendered_step",
                                             "simulator_step": absolute_tick})
            return outcome

        native.step = recorded_step
        if request.get("probe", False):
            feedback["public_state"] = summarize(public_observation(observation))
            result.update(status="probe_complete", program_ok=True, execution_complete=True)
        else:
            from aspire.sim.cap.integrations.franka.control_reduced_skill_library import (
                FrankaControlApiReducedSkillLibrary,
            )
            api = FrankaControlApiReducedSkillLibrary(env, bimanual=True, is_handover=True)
            functions = api.functions()

            def observe_public():
                nonlocal cached_public, rgb_observed_step, depth_observed_step, state_observed_step
                public = public_observation(api.get_observation())
                cached_public = public_observation(public)
                rgb_observed_step = depth_observed_step = state_observed_step = int(env._sim_step_count)
                return public

            functions["get_observation"] = observe_public
            if set(functions) != set(PUBLIC_FUNCTIONS):
                raise ValueError("upstream public API no longer matches the audited paper API")
            functions = guard_public_functions(functions, unavailable)
            if information is not None:
                functions.update(information.functions())
            trace_file = (output / "public_trace.jsonl").open("w")
            remote_failures = []

            def wrap(name, function):
                def call(*args, **kwargs):
                    before = time.monotonic()
                    call = {"index": len(feedback["calls"]), "tool": name,
                            "inputs": {"args": summarize(args), "kwargs": summarize(kwargs)}}
                    if fault_adapter is not None:
                        fault_adapter.tool_start(name, int(env._sim_step_count))
                    previous_tool = native_recorder.tool_start(call["index"], name) if native_recorder is not None else None
                    transport_failures = []
                    try:
                        monitor = (monitor_remote_transport(transport_failures) if name in REMOTE_FUNCTIONS
                                   else contextlib.nullcontext())
                        with monitor:
                            value = function(*args, **kwargs)
                        if native_recorder is not None and name in {"get_observation", "robot_observable"}:
                            native_recorder.observe(value, rgb_tick=rgb_observed_step,
                                state_tick=state_observed_step, consumed=True,
                                source="explicit_get_observation" if name == "get_observation" else "robot_observable_cached_native_camera")
                        call.update(ok=True, outputs=(summarize_grasp_result(value) if name == "plan_grasp"
                                                      else summarize(value)))
                        if name.startswith(("move_to_joints", "open_gripper", "close_gripper")):
                            snapshot(f"call-{call['index']:04d}-{name}")
                        return value
                    except Exception as exc:
                        call.update(ok=False, error={"type": type(exc).__name__, "message": str(exc)})
                        raise
                    finally:
                        if transport_failures:
                            call["transport_failures"] = transport_failures
                            remote_failures.extend({"tool": name, **failure} for failure in transport_failures)
                        call["duration_s"] = time.monotonic() - before
                        if native_recorder is not None:
                            native_recorder.tool_end(previous_tool, call)
                        feedback["calls"].append(call)
                        trace_file.write(json.dumps(call, ensure_ascii=False, allow_nan=False) + "\n")
                        trace_file.flush()
                return call

            try:
                execution = execute_public(request["source"], {name: wrap(name, fn) for name, fn in functions.items()})
                feedback.update({key: execution[key] for key in ("stdout", "stderr", "error")})
                infrastructure_failure = bool(remote_failures) or execution["transport_error"]
                result.update(status="infrastructure_error" if infrastructure_failure else "completed",
                              program_ok=execution["program_ok"], execution_complete=not infrastructure_failure)
                if remote_failures:
                    feedback["infrastructure_errors"] = remote_failures
                    if feedback["error"] is None:
                        feedback["error"] = {"type": "RemoteTransportError",
                                             "message": "A required public tool encountered a connection or HTTP 5xx service failure."}
                result["error"] = feedback["error"]
            finally:
                trace_file.close()
        result["native_success"] = bool(env.task_completed())
        if fault_adapter is not None:
            fault_receipt = fault_adapter.receipt()
            write_json(output / "challenge_actuator_fault.json", fault_receipt)
            result["challenge_actuator_fault"] = fault_receipt
        result["steps_executed"] = ticks
        result["simulator_steps"] = int(env._sim_step_count)
        checkpoint_path = output / "host/checkpoint_final.npz"
        checkpoint_metadata = aspire_checkpoint.save_checkpoint(checkpoint_path, env, checkpoint_binding,
            program_hash=result["program_hash"])
        result["checkpoint_id"] = "checkpoint_final"
        result["checkpoint_path"] = str(checkpoint_path)
        result["checkpoint_tick"] = ticks
        result["checkpoint_physics_tick"] = int(env._sim_step_count)
        result["checkpoint_binding"] = checkpoint_binding
        result["checkpoint_controller_state_hash"] = checkpoint_metadata["controller_state_hash"]
        result["checkpoint_rng_hash"] = checkpoint_metadata["rng_hash"]
        snapshot("after")
    except Exception as exc:  # noqa: BLE001 -- preserve infrastructure failure evidence
        feedback["error"] = {"type": type(exc).__name__, "message": str(exc)}
        feedback["stderr"] += traceback.format_exc()
        result["error"] = feedback["error"]
        if checking_source:
            result.update(status="program_rejected", execution_complete=True, native_success=False)
    finally:
        generation = None
        if information is not None and env is not None:
            try:
                channels = information.feedback()
            except Exception as exc:  # noqa: BLE001 -- evidence failure must preserve the primary result
                channels = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
            generation = {"schema": "fede.aspire.generation_feedback.v1",
                "information_access": request["information_access"], "channels": channels,
                "privileged_access": privileged_access}
        cleanup_errors = []
        for label, close in (
            ("trajectory", native_steps.close if native_steps is not None else None),
            ("video", writer.close if writer is not None else None),
            ("environment", env.robosuite_env.close if env is not None else None),
        ):
            if close is not None:
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 -- teardown must preserve the primary result
                    cleanup_errors.append({"component": label, "type": type(exc).__name__, "message": str(exc)})
        result["cleanup_errors"] = cleanup_errors
        result["infrastructure_failure"] = not result["execution_complete"]
        result["wall_duration_s"] = time.monotonic() - started
        result["public_feedback_path"] = str(output / "public_feedback.json")
        if generation is not None:
            write_json(output / "generation_feedback.json", generation)
            result["generation_feedback_path"] = str(output / "generation_feedback.json")
            result["privileged_access"] = privileged_access
        result["output"] = str(output)
        if native_recorder is not None:
            try:
                result["native_stream"] = native_recorder.finalize(result)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                if isinstance(exc, OSError) and exc.errno == 122:
                    raise
                result["native_recording_error"] = {"type": type(exc).__name__, "message": str(exc)}
        write_json(output / "media/video_index.json", {"playback_fps": 20,
            "sampling": "cached native/policy frames only; no added simulator observation or forward calls",
            "frames": video_frames})
        write_json(output / "public_feedback.json", feedback)
        (output / "program.stdout").write_text(feedback["stdout"])
        (output / "program.stderr").write_text(feedback["stderr"])
        write_json(output / "result.json", result)
        os.chdir(previous_cwd)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, help="JSON file, or - for stdin")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    request = json.load(sys.stdin) if args.request == "-" else json.loads(Path(args.request).read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "worker.log").open("a") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        result = run_attempt(request, output)
    write_artifact_manifest(output)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["execution_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
