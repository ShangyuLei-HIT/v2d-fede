"""Pure service identity, availability, and repair-protocol boundaries.

No policy, robot/model execution, or campaign evidence traversal lives here.
"""
from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from urllib.parse import urlsplit

GRASPING_IDENTITY_KEYS = (
    "backend", "variant", "model_repository", "model_revision", "source_revision",
    "checkpoint_sha256", "checkpoint_hash_kind", "runtime_source_manifest_sha256", "adapter_sha256",
)


def optional_tool(config, name):
    value = config.get(name)
    if value is None:
        return {"enabled": False}
    if not isinstance(value, dict) or type(value.get("enabled", False)) is not bool:
        raise ValueError(name + ".enabled must be boolean")
    return dict(value) if value.get("enabled") else {"enabled": False}


def tool_protocol(config):
    return {"perception": config.get("perception"),
            "pointing": optional_tool(config, "pointing"),
            "grasping": optional_tool(config, "grasping")}


def same_tool_protocol(first, second):
    return tool_protocol(first) == tool_protocol(second)


def grasping_url(config):
    value = optional_tool(config, "grasping")
    if not value["enabled"]:
        return None
    url = value.get("service_url", "http://127.0.0.1:8115")
    parsed = urlsplit(url) if isinstance(url, str) else None
    if (parsed is None or parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or parsed.username or parsed.password or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment or parsed.port is None):
        raise ValueError("grasping.service_url must be a plain loopback HTTP origin with a port")
    return url.rstrip("/")


def verify_grasping_identity(expected, actual):
    if not isinstance(actual, dict):
        raise TypeError("grasping metadata must be an object")
    for key in GRASPING_IDENTITY_KEYS:
        if not expected.get(key) or actual.get(key) != expected[key]:
            raise ValueError("grasping service identity differs from frozen config: " + key)
    for key in ("checkpoint_sha256", "runtime_source_manifest_sha256", "adapter_sha256"):
        if not isinstance(actual[key], str) or not re.fullmatch(r"[0-9a-f]{64}", actual[key]):
            raise ValueError("grasping service has an invalid " + key)
    if actual.get("fully_loaded") is not True:
        raise ValueError("grasping service lacks complete verified weights")
    path = Path(expected["service_script"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != actual["adapter_sha256"]:
        raise ValueError("running grasping adapter differs from the pinned source")
    for key in ("inference", "runtime_packages", "output_contract"):
        if not isinstance(actual.get(key), dict) or not actual[key]:
            raise ValueError("grasping service lacks disclosed " + key)
    return {key: actual[key] for key in (*GRASPING_IDENTITY_KEYS, "fully_loaded",
                                       "inference", "runtime_packages", "output_contract")}


def grasping_transition(current, previous):
    old, new = optional_tool(previous, "grasping"), optional_tool(current, "grasping")
    if old == new:
        return None
    reason = current.get("development", {}).get("grasping_change_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("a grasping change requires development.grasping_change_reason")
    return {"schema": "fede.aspire.grasping-transition.v1", "reason": reason,
            "previous": old, "current": new, "previous_costs_retained": True,
            "previous_scores_pooled_with_current": False, "native_environment_and_grader_changed": False}


def repair_protocol_transition(current, previous):
    """Return None for equal protocols, a declared bridge, or False when incompatible."""
    flag = current.get("feedback", {}).get("cross_grasping_repair", False)
    if type(flag) is not bool:
        raise ValueError("feedback.cross_grasping_repair must be boolean")
    old, new = tool_protocol(previous), tool_protocol(current)
    if old == new:
        return None
    if not flag or any(old[key] != new[key] for key in ("perception", "pointing")):
        return False
    transition = grasping_transition(current, previous)
    if transition is None:
        return False
    return {**transition, "scope": "failed source and public traces for implementation repair only",
            "prior_scores_are_current_protocol_evidence": False,
            "source_tool_protocol": old, "current_tool_protocol": new}


def worker_tool_settings(config):
    return {"pointing_enabled": optional_tool(config, "pointing")["enabled"],
            "grasping_enabled": optional_tool(config, "grasping")["enabled"],
            "grasping_service_url": grasping_url(config)}


def configure_worker_tools(request, environment):
    """Configure before upstream imports; absent settings preserve standalone legacy requests."""
    settings = request.get("tool_services")
    if settings is None:
        return set()
    if not isinstance(settings, dict) or any(type(settings.get(key)) is not bool
                                            for key in ("pointing_enabled", "grasping_enabled")):
        raise ValueError("invalid parent-owned tool service settings")
    unavailable = set()
    if not settings["pointing_enabled"]:
        unavailable.add("point_prompt_molmo")
    if settings["grasping_enabled"]:
        url = grasping_url({"grasping": {"enabled": True, "service_url": settings.get("grasping_service_url")}})
        environment["GRASPNET_SERVICE_URL"] = url
    else:
        unavailable.add("plan_grasp")
        environment.pop("GRASPNET_SERVICE_URL", None)
    return unavailable


def check_unavailable_tool_references(source, unavailable):
    names = {node.id for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    blocked = sorted(names & set(unavailable))
    if blocked:
        raise ValueError("public tools unavailable under the frozen protocol: " + ", ".join(blocked))


def guard_public_functions(functions, unavailable):
    def blocked(name):
        def call(*args, **kwargs):
            raise ValueError("public tool unavailable under the frozen protocol: " + name)
        return call
    return {name: blocked(name) if name in unavailable else fn for name, fn in functions.items()}


GRASPING_PUBLIC_CONTRACT = (
    "plan_grasp uses the declared grasping backend and returns camera-frame proposals in metres. "
    "The public robot wrapper right-multiplies each service pose by Trans(0,0,0.12) exactly once; "
    "it is not an offset-free pass-through. For FineGrasp R_F=[a,b,c], observed seed p and "
    "predicted depth d, the service maps to R_C=[b,c,a], t_C=p+(d-0.1034)*a. The public returned "
    "pose is R_A=R_C, t_A=p+(d+0.0166)*a. Do not repeat the wrapper shift. Define G=pose_mat@T_A "
    "using the same observation; G is the returned proposal in robot0-base. CGN closes along "
    "local X, whereas the nominal PyRoki panda_hand closes along local Y. The published CGN "
    "hand/finger meshes equal the URDF meshes rotated by Rz(+pi/2), with the same palm origin. "
    "Thus nominal hand H=T_C@Rz(pi/2); after the IK wrapper's -0.107 local-Z shift, the nominal "
    "URDF input is U_nom=G@Rz(pi/2)@Trans(0,0,-0.013), with R_U=[c,-b,a]. "
    "For the pinned generic simulator palm, also account for its already-audited model/base "
    "difference: H_sim=A_mount@U@Trans(0,0,-0.107)@E, where E=SE3(Rz(delta),[0,0,-0.0005]), "
    "delta=-0.000492624376086435 radians, and A_mount=Trans(0,0,-0.01) for either upright "
    "arm, including their yaw difference. Matching the proposed palm therefore gives "
    "U=inv(A_mount)@G@Rz(pi/2-delta)@Trans(0,0,-0.0125). This complete simulator-palm "
    "formula replaces the nominal formula; do not apply both or apply either to an existing "
    "IK-input pose. Its WXYZ quaternion is q_G Hamilton-multiplied by q_z(pi/2-delta). "
    "These are palm-reference registrations, never corrections to observed object points. "
    "The simulator finger roots are at local z=0.0524 versus 0.0584 in the nominal URDF and "
    "have different contact pads; palm registration does not make collision/contact geometry "
    "identical or prove reachability, arrival, retention, or task success. Sources: public "
    "control_reduced.py:434-436,649-673; generic Panda URDF hand/TCP/finger joints; published "
    "CGN meshes; generic robot.xml:221 and panda_gripper.xml:14-18,28-45."
)
