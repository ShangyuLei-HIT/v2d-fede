"""G1/TIAGO cuRobo models derived from their physical MJCF, never Panda geometry.

Adaptation of ASPIRE providers/curobo/dual.py's generated, cached URDF/config
boundary (fa00f0ef2bc1d91d594b9aa502c22133c9f538f7, Apache-2.0).
Only model conversion lives here; path search remains upstream cuRobo.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
SOURCES = {
    "g1_dex3": ROOT / "assets/real2sim/logistics_sorting_benchmark/assets/robot/g1_grasp/g1_closd_grasp_deploy.xml",
    "pal_tiago_dual": ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml",
}
_MODEL_PATHS = {}
_EXACT_MODELS = {}
CARRIED_SPHERES_PER_ARM = 256

# The concentric TIAGO wrist shells are poorly represented by overlapping
# spheres. Only these pairs use the source convex-mesh narrow phase instead;
# they are never exempted from the final whole-path collision check.
EXACT_SELF_PAIRS = {
    'pal_tiago_dual': [(f'arm_{side}_5_link', f'arm_{side}_7_link') for side in ('left', 'right')],
}


def source_pair_collisions(robot, configurations):
    import mujoco
    pairs = {frozenset(pair) for pair in EXACT_SELF_PAIRS.get(robot, [])}
    if not pairs:
        return []
    key = (robot, SOURCES[robot].stat().st_mtime_ns)
    if key not in _EXACT_MODELS:
        _EXACT_MODELS[key] = mujoco.MjModel.from_xml_path(str(SOURCES[robot]))
    model = _EXACT_MODELS[key]
    data = mujoco.MjData(model)
    addresses = {model.joint(j).name: int(model.jnt_qposadr[j]) for j in range(model.njnt)
                 if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}
    for index, configuration in enumerate(configurations):
        for name, value in configuration.items():
            if name in addresses:
                data.qpos[addresses[name]] = value
        mujoco.mj_forward(model, data)
        for contact in data.contact:
            names = [model.body(int(model.geom_bodyid[g])).name for g in contact.geom]
            if frozenset(names) in pairs and contact.dist < -1e-4:
                return [{'sample': index, 'links': names, 'penetration_m': float(-contact.dist)}]
    return []


def digest(value):
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                               separators=(",", ":")).encode()).hexdigest()


def provider_revision():
    names = ["logistics_planning_models.py", "logistics_planning_scene.py", "logistics_planning_service.py", "logistics_planning_costs.py", "logistics_carry.py", "source_collision_geometry.py"]
    files = {name: "sha256:" + hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}
    upstream = ROOT / "renference/code/ASPIRE/src/cap_harness/providers/curobo/service.py"
    files["upstream_service"] = "sha256:" + hashlib.sha256(upstream.read_bytes()).hexdigest()
    files["curobo_commit"] = "a35a708ecfbb26eb9ab2d7ef22c65919c4fae4a9"
    for path in sorted((ROOT / "configs/eal/planning").glob("*")):
        if path.is_file(): files[path.name] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    return digest(files)


def _g1_collision_config(native_links):
    """Reuse the pinned G1/Dex3 configuration, mapping fixed cosmetic links."""
    import yaml
    from logistics_benchmark.runtime.helpers.geometry import joint_origin
    root = ROOT / "configs/eal/planning"
    cfg = yaml.safe_load((root / "upstream_unitree_g1.yml").read_text())["kinematics"]
    original = ET.parse(root / "upstream_g1_29dof_with_hand.urdf").getroot()
    by_child = {j.find("child").get("link"): j for j in original.findall("joint")}
    mapped, result = {}, {}
    for name, values in cfg["collision_spheres"].items():
        link, chain = name, []
        while link not in native_links:
            node = by_child[link]
            if node.get("type") != "fixed": raise ValueError("G1 collision frame needs a missing moving link")
            chain.append(joint_origin(node)); link = node.find("parent").get("link")
        tf = np.eye(4)
        for frame in reversed(chain): tf = tf @ frame
        mapped[name] = link
        for sphere in values:
            result.setdefault(link, []).append({"center": (tf[:3,:3] @ sphere["center"] + tf[:3,3]).tolist(),
                                               "radius": sphere["radius"]})
    ignore = {link: [] for link in result}
    for name, others in cfg["self_collision_ignore"].items():
        first = mapped.get(name, name)
        if first not in result: continue
        for other in others:
            second = mapped.get(other, other)
            if second in result and second != first: ignore[first].append(second)
    return result, ignore


def _fit_source_mesh(vertices, faces):
    """Use cuRobo's own fitting implementation, never a new fitting algorithm."""
    import torch
    import trimesh
    from curobo.sphere_fit import fit_spheres_to_mesh, SphereFitType
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).convex_hull
    state = np.random.get_state()
    try:
        np.random.seed(0)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(0)
            result = fit_spheres_to_mesh(mesh, sphere_density=1., fit_type=SphereFitType.MORPHIT,
                                         iterations=200, compute_metrics=True)
    finally:
        np.random.set_state(state)
    centers = np.asarray(result.centers.detach().cpu())
    radii = np.asarray(result.radii.detach().cpu()).reshape(-1)
    if not len(radii) or not np.isfinite(centers).all() or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("source mesh sphere fitting failed")
    return ([{"center":p.tolist(),"radius":float(r)} for p,r in zip(centers,radii)],
            {"method":"upstream_curobo_MORPHIT", "seed":0, "fit_time_s":result.fit_time_s,
             "metrics":vars(result.metrics), "debug":result.debug_info,
             "determinism":"Torch seeded; frozen fitted-output hash is authoritative for upstream mesh sampling"})


def cover_box(low, high, pitch=.045):
    """Conservative solid sphere cover; includes interiors, not just vertices."""
    low, high = np.asarray(low), np.asarray(high)
    count = np.maximum(1, np.ceil((high - low) / pitch).astype(int))
    spacing = (high - low) / count
    axes = [low[i] + (np.arange(count[i]) + .5) * spacing[i] for i in range(3)]
    centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    radius = float(np.linalg.norm(spacing) / 2 + .001)
    return [{"center": p.tolist(), "radius": radius} for p in centers]


def cover_link_box(low, high, pitch=.045):
    """Conservative capsule-like cover along the source box's longest axis.

    Full 3-D voxel covers of the stationary torso create thousands of redundant
    spheres. A row of circumscribed spheres covers the same solid with a bounded
    cost; its larger cross-section remains explicit conservative geometry.
    """
    low, high = np.asarray(low), np.asarray(high)
    extent = high-low
    axis = int(np.argmax(extent))
    count = max(1,int(np.ceil(extent[axis]/pitch)))
    cell = extent.copy(); cell[axis] /= count
    centers = np.repeat(((low+high)/2)[None],count,axis=0)
    centers[:,axis] = low[axis]+(np.arange(count)+.5)*cell[axis]
    radius = float(np.linalg.norm(cell)/2 + .001)
    return [{"center":p.tolist(),"radius":radius} for p in centers]


def build_model(robot, profile, output):
    """Export source joint frames/limits and explicit fitted collision geometry.

    MuJoCo compiles defaults, mesh scales and collision origins read-only. No
    runtime simulator is created or stepped, and no native state is written.
    """
    import mujoco
    import yaml
    source = SOURCES[robot]
    source_hash = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    description = ET.parse(source).getroot()
    mesh_root = source.parent / description.find("compiler").get("meshdir", ".")
    dependencies = [mesh_root / item.get("file") for item in description.findall("asset/mesh")]
    stamp = tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in dependencies)
    collision_config_hash = digest({path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "configs/eal/planning").glob("*")) if path.is_file()})
    cache_key = (robot, source_hash, collision_config_hash, digest(profile), stamp, str(Path(output).resolve()))
    if cache_key in _MODEL_PATHS and _MODEL_PATHS[cache_key].is_file():
        return _MODEL_PATHS[cache_key]
    model = mujoco.MjModel.from_xml_path(str(source))
    collision_hash = hashlib.sha256(b"".join(np.asarray(a).tobytes() for a in
        (model.mesh_vert, model.geom_type, model.geom_pos, model.geom_quat, model.geom_size))).hexdigest()
    frozen_fit = None
    fitted_path = ROOT / "configs/eal/planning/tiago_source_spheres_v1.json"
    if robot == "pal_tiago_dual" and fitted_path.is_file():
        frozen_fit = json.loads(fitted_path.read_text())
        if (frozen_fit.get("robot") != robot or frozen_fit.get("source_sha256") != source_hash
                or frozen_fit.get("compiled_collision_sha256") != collision_hash
                or frozen_fit.get("geometry_sha256") != digest(frozen_fit["spheres"])):
            raise ValueError("frozen source sphere geometry no longer matches the physical TIAGO model")
    identity = digest({"source": source_hash, "collision_config": collision_config_hash,
                       "compiled_collision": collision_hash, "profile": profile, "converter": 7})
    directory = Path(output) / identity[7:31]
    config_path = directory / "robot.yml"
    if config_path.is_file():
        _MODEL_PATHS[cache_key] = config_path
        return config_path
    directory.mkdir(parents=True, exist_ok=True)
    tree = ET.Element("robot", name=robot)
    names = [model.body(i).name for i in range(model.nbody)]
    root_id = model.body("pelvis" if robot == "g1_dex3" else "base_link").id
    robot_bodies = {root_id}
    for body in range(root_id + 1, model.nbody):
        if int(model.body_parentid[body]) in robot_bodies:
            robot_bodies.add(body)
    base_link = names[root_id]
    parents, spheres, joints, fit_reports = {}, {}, [], []

    def link(name):
        ET.SubElement(tree, "link", name=name)

    def joint(name, parent, child, position, rotation, *, kind="fixed", axis=None, limits=None, effort=None):
        node = ET.SubElement(tree, "joint", name=name, type=kind)
        ET.SubElement(node, "parent", link=parent)
        ET.SubElement(node, "child", link=child)
        rpy = Rotation.from_quat(np.roll(rotation, -1)).as_euler("xyz")
        ET.SubElement(node, "origin", xyz=" ".join(map(str, position)), rpy=" ".join(map(str, rpy)))
        if axis is not None:
            ET.SubElement(node, "axis", xyz=" ".join(map(str, axis)))
            ET.SubElement(node, "limit", lower=str(limits[0]), upper=str(limits[1]), effort=str(effort), velocity="0.5")
        parents[child] = parent

    for body in sorted(robot_bodies):
        name = names[body]
        link(name)
        if body != root_id:
            moving = [j for j in range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body])
                      if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
            if not moving:
                joint(name + "_fixed", names[model.body_parentid[body]], name, model.body_pos[body], model.body_quat[body])
            else:
                pre = name + "_origin"
                link(pre)
                joint(pre + "_fixed", names[model.body_parentid[body]], pre, model.body_pos[body], model.body_quat[body])
                previous, anchor = pre, np.zeros(3)
                for j in moving:
                    if model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                        raise ValueError("unsupported physical joint type")
                    joint_name = model.joint(j).name
                    child = joint_name + "_anchor"
                    link(child)
                    limits = profile.get("joints", {}).get(joint_name, {}).get("control_limits")
                    limits = limits or (model.jnt_range[j].tolist() if model.jnt_limited[j] else [-1000., 1000.])
                    kind = "prismatic" if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else "revolute"
                    source_joint = profile.get("joints", {}).get(joint_name, {})
                    effort = source_joint.get("max_force_or_torque")
                    if effort is None:
                        effort = profile.get("native_robot_manifest", {}).get("joint_limits", {}).get(joint_name, {}).get("effort_nm")
                    if effort is None:
                        effort = float(np.max(np.abs(model.jnt_actfrcrange[j])))
                    if not np.isfinite(effort) or effort <= 0: raise ValueError("source actuator effort limit unavailable: " + joint_name)
                    joint(joint_name, previous, child, model.jnt_pos[j] - anchor, [1, 0, 0, 0],
                          kind=kind, axis=model.jnt_axis[j], limits=limits, effort=effort)
                    joints.append(joint_name)
                    previous, anchor = child, model.jnt_pos[j]
                joint(name + "_offset", previous, name, -anchor, [1, 0, 0, 0])
        for g in range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]):
            if frozen_fit is not None:
                continue
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            kind, size = model.geom_type[g], model.geom_size[g]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                low, high = vertices.min(axis=0), vertices.max(axis=0)
            elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                extent = np.array([size[0], size[0], size[1] + (size[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
                low, high = -extent, extent
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                low, high = np.full(3, -size[0]), np.full(3, size[0])
            elif kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                low, high = -size, size
            else:
                raise ValueError("unsupported robot collision geometry: " + str(kind))
            rotation = Rotation.from_quat(np.roll(model.geom_quat[g], -1)).as_matrix()
            if kind == mujoco.mjtGeom.mjGEOM_MESH and robot == "pal_tiago_dual":
                faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh]+model.mesh_facenum[mesh]]
                fitted, report = _fit_source_mesh(vertices, faces)
                fit_reports.append({"link":name,"source_mesh":model.mesh(mesh).name,**report})
            else:
                fitted = cover_link_box(low, high)
            for sphere in fitted:
                sphere["center"] = (rotation @ sphere["center"] + model.geom_pos[g]).tolist()
                spheres.setdefault(name, []).append(sphere)
    tools = {}
    for arm in ("left", "right"):
        tool = arm + "_planning_tcp"
        parent = arm + "_wrist_yaw_link" if robot == "g1_dex3" else "arm_" + arm + "_7_link"
        if robot == "g1_dex3":
            # Source URDF palm includes a fixed offset from wrist yaw.
            from .g1_kinematics import G1Kinematics
            G1Kinematics()  # makes the existing benchmark geometry helpers available
            from logistics_benchmark.runtime.helpers.geometry import joint_origin
            # Read the actual fixed chain rather than assume a palm offset.
            urdf = ET.parse(ROOT / "assets/real2sim/logistics_sorting_benchmark/assets/robot/g1_29dof_with_hand.urdf").getroot()
            by_child = {n.find("child").get("link"): n for n in urdf.findall("joint")}
            child, chain = arm + "_hand_palm_link", []
            while child != parent:
                node = by_child[child]
                if node.get("type") != "fixed":
                    raise ValueError("planning TCP must be source-fixed to wrist")
                chain.append(joint_origin(node))
                child = node.find("parent").get("link")
            tf = np.eye(4)
            for matrix in reversed(chain): tf = tf @ matrix
        else:
            tf = np.eye(4)
            tf[:3, 3] = profile["end_effectors"][arm]["grasp_offset_m"]
        link(tool)
        joint(tool + "_fixed", parent, tool, tf[:3, 3], np.roll(Rotation.from_matrix(tf[:3, :3]).as_quat(), 1))
        tools[arm] = tool
    upstream_ignore = {}
    if robot == "g1_dex3":
        spheres, upstream_ignore = _g1_collision_config({names[b] for b in robot_bodies})
    elif frozen_fit is not None:
        spheres = frozen_fit["spheres"]
        fit_reports = frozen_fit["fit_reports"]
    # Physical neighbours, explicit MJCF exclusions and the same-robot pinned
    # cuRobo assembly rules; no cross-arm paths are independently composed.
    physical_parent = {names[b]: names[model.body_parentid[b]] for b in robot_bodies if b != root_id}
    ignore = {name: [other for other in spheres if physical_parent.get(name) == other or physical_parent.get(other) == name]
              for name in spheres}
    for pair in model.exclude_signature:
        a, b = names[int(pair) >> 16], names[int(pair) & 65535]
        if a in ignore and b in spheres: ignore[a].append(b)
    for name, others in upstream_ignore.items():
        ignore.setdefault(name, []).extend(others)
    for first, second in EXACT_SELF_PAIRS.get(robot, []):
        ignore.setdefault(first, []).append(second)
    # Fixed capacity lets cuRobo update carried geometry without re-warming.
    for arm, tool in tools.items():
        name = arm + "_carried_geometry"
        link(name)
        joint(name + "_fixed", tool, name, [0, 0, 0], [1, 0, 0, 0])
        spheres[name] = [{"center": [0., 0., 0.], "radius": -100.}] * CARRIED_SPHERES_PER_ARM
        ignore[name] = [n for n in spheres if (n.startswith(arm + "_hand_") or n.startswith("gripper_" + arm))]
        for other in ignore[name]: ignore.setdefault(other, []).append(name)
    ET.ElementTree(tree).write(directory / "robot.urdf", encoding="utf-8", xml_declaration=True)
    cfg = {"format_version": 2.0, "urdf_path": str(directory / "robot.urdf"), "asset_root_path": str(directory),
           "base_link": base_link, "tool_frames": list(tools.values()), "collision_link_names": list(spheres),
           "collision_spheres": spheres, "collision_sphere_buffer": 0., "self_collision_ignore": ignore,
           "self_collision_buffer": {name: 0. for name in spheres}, "mesh_link_names": [],
           "cspace": {"joint_names": joints, "default_joint_position": [0.] * len(joints),
                      "null_space_weight": [1.] * len(joints), "cspace_distance_weight": [1.] * len(joints),
                      "max_acceleration": 5., "max_jerk": 100.}}
    config_path.write_text(yaml.safe_dump({"robot_cfg": {"kinematics": cfg}}, sort_keys=False))
    (directory / "provenance.json").write_text(json.dumps({"robot": robot, "source": str(source),
        "source_sha256": source_hash, "identity": identity, "tools": tools,
        "collision_cover": "pinned G1/Dex3 fitted link spheres" if robot == "g1_dex3" else "source-mesh cuRobo fitted spheres plus conservative analytic covers",
        "source_mesh_fits": fit_reports,
        "exact_source_mesh_self_collision_pairs": EXACT_SELF_PAIRS.get(robot, []),
        "planning_velocity_cap_si_s": .5,
        "velocity_cap_source": "conservative planning policy matching the existing .02rad/.04s interpolation; not a claimed hardware limit",
        "sphere_count": sum(map(len, spheres.values())), "source_joint_order": joints}, indent=2))
    _MODEL_PATHS[cache_key] = config_path
    return config_path
