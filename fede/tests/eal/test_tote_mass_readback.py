"""Independent USD source mass checks, without changing physical inventory."""
import copy
import json

import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics
from fede.eal.scenes.compiler import compile_inventory_mass_readback
from fede.eal.scenes.tote_mass import prepare_mass_provenance
from fede.eal.scenes.validation import _validate_inventory_mass_readback


def fixture():
    spec = prepare_mass_provenance({"task": {"id": "tote_exchange"}, "task_binding": {
        "native_manifest": {"bins": [
            {"id": "old", "prim_path": "/World/Totes/old", "mass_kg": 2., "expected_product_ids": ["a", "b"]},
            {"id": "reserve", "prim_path": "/World/Totes/reserve", "mass_kg": 1.8, "expected_product_ids": []}],
            "products": [
                {"id": "a", "prim_path": "/World/Goods/a", "mass_kg": .1, "belongs_to": "old"},
                {"id": "b", "prim_path": "/World/Goods/b", "mass_kg": .2, "belongs_to": "old", "initially_spilled": True}],
            "inventory_products": [], "mass_provenance": {"loaded_tote_total_mass_kg": 2.72}}}})
    stage = Usd.Stage.CreateInMemory()
    for item in spec["task_binding"]["native_manifest"]["bins"] + spec["task_binding"]["native_manifest"]["products"]:
        body = UsdGeom.Cube.Define(stage, item["prim_path"]).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(item["mass_kg"])
    return stage, spec


def test_reopened_float32_mass_ledger_preserves_owner_spill_scope_and_items(tmp_path):
    stage, spec = fixture()
    frozen = copy.deepcopy(spec)
    receipt = compile_inventory_mass_readback(stage, spec, tmp_path)
    assert spec == frozen
    target = tmp_path / "scene.usda"
    stage.GetRootLayer().Export(str(target))
    reopened = Usd.Stage.Open(str(target))
    readback = json.loads((tmp_path / "inventory_mass_readback.json").read_text())
    assert receipt == readback
    totals = _validate_inventory_mass_readback(reopened, spec, readback)
    assert totals["bin_count"] == totals["product_count"] == 2
    assert readback["bin_mass_ledger"]["old"]["cargo_mass_kg"] == pytest.approx(.3)
    assert readback["bin_mass_ledger"]["old"]["initially_spilled_product_ids"] == ["b"]
    assert readback["cargo_semantics"] == "registered_owner_inventory_not_runtime_payload"
    assert not readback["native_tensor_readback"] and not readback["measured_real"]


@pytest.mark.parametrize("bad", ["mass", "mass_and_receipt", "missing_mass", "disabled_body", "gross",
    "owner_list", "dtype", "real_claim", "body_roster", "stale_ledger", "units"])
def test_native_mass_ledger_rejects_physics_or_consistent_metadata_tampering(tmp_path, bad):
    stage, spec = fixture()
    receipt = compile_inventory_mass_readback(stage, spec, tmp_path)
    body = stage.GetPrimAtPath("/World/Goods/a")
    if bad in {"mass", "mass_and_receipt"}:
        UsdPhysics.MassAPI(body).GetMassAttr().Set(.15)
        if bad == "mass_and_receipt":
            receipt["body_masses"]["a"]["authored_mass_kg"] = UsdPhysics.MassAPI(body).GetMassAttr().Get()
    elif bad == "missing_mass":
        UsdPhysics.MassAPI(body).GetMassAttr().Clear()
    elif bad == "disabled_body":
        UsdPhysics.RigidBodyAPI(body).CreateRigidBodyEnabledAttr(False)
    elif bad == "gross":
        receipt["bin_mass_ledger"]["old"]["gross_mass_kg"] += .01
    elif bad == "owner_list":
        receipt["bin_mass_ledger"]["reserve"]["product_ids"] = ["a"]
    elif bad == "dtype":
        receipt["body_masses"]["a"]["native_dtype"] = "float64"
    elif bad == "real_claim":
        receipt["measured_real"] = True
    elif bad == "body_roster":
        receipt["body_masses"].pop("a")
    elif bad == "stale_ledger":
        spec["task_binding"]["native_manifest"]["mass_provenance"]["bin_mass_ledger"]["old"]["cargo_mass_kg"] += .01
    else:
        UsdPhysics.SetStageKilogramsPerUnit(stage, .001)
    with pytest.raises(ValueError):
        _validate_inventory_mass_readback(stage, spec, receipt)


def test_legacy_mass_metadata_has_no_retroactive_readback_requirement(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    assert compile_inventory_mass_readback(stage, {"task_binding": {
        "native_manifest": {"mass_provenance": {"loaded_tote_total_mass_kg": 2.72}}}}, tmp_path) is None
    assert list(tmp_path.iterdir()) == []
