"""CPU USD scanner identity checks; no PhysX or camera execution is claimed."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom

from fede.eal.backends.tote_scanner import native_label_read


def scanner_fixture(monkeypatch, barcode):
    stage = Usd.Stage.CreateInMemory()
    root = "/World/Task/Totes/loaded_tote"
    UsdGeom.Xform.Define(stage, root)
    label = UsdGeom.Mesh.Define(stage, root + "/ToteCode")
    label.CreatePointsAttr([[-.05, -.05, 1], [-.05, .05, 1], [.05, .05, 1], [.05, -.05, 1]])
    label.GetPrim().CreateAttribute("eal:barcode", Sdf.ValueTypeNames.String).Set(barcode)
    query = SimpleNamespace(raycast_closest=lambda eye, direction, distance: {
        "hit": True, "collision": root + "/ToteCode/Backing", "distance": distance - .02})
    omni, physx = ModuleType("omni"), ModuleType("omni.physx")
    physx.get_physx_scene_query_interface = lambda: query
    omni.physx = physx
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.physx", physx)
    calls = []

    def read(**kwargs):
        calls.append(kwargs)
        return {"accepted": True}

    backend = SimpleNamespace(stage=stage, camera=object(),
        manifest={"bins": [{"id": "loaded_tote", "prim_path": root, "code": "EXPECTED-TOTE-CODE"}], "regions": {}},
        bodies={}, camera_local=np.diag([1., -1., -1., 1.]),
        camera_mount=SimpleNamespace(get_world_pose=lambda: (np.zeros(3), np.array([1., 0, 0, 0]))),
        terminal=SimpleNamespace(read_label=read))
    return backend, calls


def test_native_scanner_cannot_replace_an_actual_wrong_barcode_with_requested_entity_id(monkeypatch):
    backend, calls = scanner_fixture(monkeypatch, "WRONG-TOTE-CODE")
    try:
        result = native_label_read(backend, {"transaction_id": "t", "entity_id": "loaded_tote"},
                                   {"sim_time": 0.1, "sample_id": "sample"})
    except ValueError:
        return
    assert result["accepted"] is False
    assert not calls or calls[0]["label"]["entity_id"] != "loaded_tote"


def test_native_scanner_accepts_metadata_identity_matching_the_requested_entity(monkeypatch):
    backend, calls = scanner_fixture(monkeypatch, "EXPECTED-TOTE-CODE")
    result = native_label_read(backend, {"transaction_id": "t", "entity_id": "loaded_tote"},
                               {"sim_time": 0.1, "sample_id": "sample"})
    assert result["accepted"] is True
    assert result["barcode_value"] == "EXPECTED-TOTE-CODE"
    assert calls[0]["label"]["entity_id"] == "loaded_tote"
    assert calls[0]["label"]["barcode_value"] == "EXPECTED-TOTE-CODE"


def test_native_scanner_rejects_missing_manifest_barcode_binding(monkeypatch):
    backend, _ = scanner_fixture(monkeypatch, "EXPECTED-TOTE-CODE")
    del backend.manifest["bins"][0]["code"]
    with pytest.raises(ValueError, match="barcode"):
        native_label_read(backend, {"transaction_id": "t", "entity_id": "loaded_tote"},
                          {"sim_time": 0.1, "sample_id": "sample"})
