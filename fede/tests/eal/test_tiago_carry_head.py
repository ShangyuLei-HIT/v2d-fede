"""Original head collision geometry against the unchanged tote compound."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from fede.eal.tiago_grasp_geometry import tote_boxes

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml"


@pytest.fixture(scope="module")
def head_tote_model():
    mujoco = pytest.importorskip("mujoco")
    tree = ET.parse(SOURCE)
    tree.getroot().find("compiler").set("meshdir", str(SOURCE.parent / "assets"))
    crate = ET.SubElement(tree.getroot().find("worldbody"), "body", name="audit_crate")
    ET.SubElement(crate, "freejoint", name="audit_crate_joint")
    # The original measured physical asset; no collision dimensions change.
    half = [.3000240898132324, .2002172660827637, .21403823856264353]
    for part in tote_boxes(half):
        ET.SubElement(crate, "geom", name="audit_" + part["name"], type="box",
            size=" ".join(map(str, (part["max"] - part["min"]) / 2)),
            pos=" ".join(map(str, (part["max"] + part["min"]) / 2)), mass=".01")
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    return mujoco, model


@pytest.mark.parametrize("torso", [.33, .3465])
@pytest.mark.parametrize("grasp_z", [1.317, 1.385])
def test_raised_head_clears_loaded_and_empty_compact_totes(head_tote_model, torso, grasp_z):
    """Neutral pitch reproduces the collision; raised pitch gives real clearance."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    mujoco, model = head_tote_model
    data = mujoco.MjData(model)
    heads = []
    for body_name in ("head_1_link", "head_2_link"):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        heads.extend(range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]))
    crate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "audit_crate")
    pieces = range(model.body_geomadr[crate], model.body_geomadr[crate] + model.body_geomnum[crate])
    crate_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "audit_crate_joint")
    address = model.jnt_qposadr[crate_joint]
    quat = Rotation.from_euler("z", -np.pi / 2).as_quat()
    gaps = {}
    for pitch in (0., .40):
        mujoco.mj_resetData(model, data)
        data.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
        for name, value in (("torso_lift_joint", torso), ("head_2_joint", pitch)):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[joint]] = value
        data.qpos[address:address + 7] = [.43, 0., grasp_z - .1770382385626435, quat[3], *quat[:3]]
        mujoco.mj_forward(model, data)
        gaps[pitch] = min(mujoco.mj_geomDistance(model, data, h, p, .1, None)
            for h in heads for p in pieces)
    assert gaps[0.] < -.003
    assert gaps[.40] > .017
