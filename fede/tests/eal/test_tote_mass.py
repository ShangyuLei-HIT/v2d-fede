"""Final-roster accounting must neither mutate physics nor hide stale ownership."""
from __future__ import annotations

import copy
import json
import math

import pytest

from fede.eal.scenes.tote_mass import MASS_PROVENANCE_SCHEMA, prepare_mass_provenance


def fixture():
    native = {
        "bins": [
            {"id": "old", "mass_kg": 2., "prim_path": "/Totes/old", "expected_product_ids": ["a", "b"]},
            {"id": "reserve", "mass_kg": 1.8, "prim_path": "/Totes/reserve", "expected_product_ids": []},
            {"id": "other", "mass_kg": 2.1, "prim_path": "/Totes/other", "expected_product_ids": ["c"]},
        ],
        "products": [
            {"id": "a", "mass_kg": .1, "belongs_to": "old", "prim_path": "/Goods/a", "initially_spilled": False},
            {"id": "b", "mass_kg": .2, "belongs_to": "old", "prim_path": "/Goods/b", "initially_spilled": True},
        ],
        "inventory_products": [
            {"id": "c", "mass_kg": .4, "belongs_to": "other", "prim_path": "/Goods/c"},
        ],
        "task_spec": {"goal": {"old_bin_id": "old", "product_ids": ["a", "b"]}},
        "mass_provenance": {
            "loaded_tote_total_mass_kg": 2.72, "cargo_mass_per_loaded_tote_kg": .72,
            "source_heavy_cargo_mass_kg_by_role": {"old": 4.24}, "note": "original source template",
        },
    }
    return {"task": {"id": "tote_exchange"}, "task_binding": {"native_manifest": native},
            "entities": [{"entity_id": "old", "physics": {"mass_kg": 2.}, "position": [1,2,3]}],
            "constraints": {"success": "unchanged frozen predicates"}}


def native(spec):
    return spec["task_binding"]["native_manifest"]


def test_actual_registered_ledger_spill_scope_and_physics_are_unchanged():
    original = fixture()
    saved = copy.deepcopy(original)
    result = prepare_mass_provenance(original)
    assert original == saved
    n = native(result)
    p = n["mass_provenance"]
    assert p["schema"] == MASS_PROVENANCE_SCHEMA
    assert p["source"] == "authored_native_item_masses"
    assert p["measured_real"] is False and p["native_mass_readback"] is False
    assert p["cargo_semantics"] == "registered_owner_inventory_not_runtime_payload"
    assert p["bin_mass_ledger"]["old"] == {
        "empty_mass_kg": 2., "cargo_mass_kg": math.fsum([.1,.2]),
        "gross_mass_kg": math.fsum([2.,.1,.2]), "product_ids": ["a","b"],
        "initially_spilled_product_ids": ["b"],
    }
    assert p["bin_mass_ledger"]["reserve"]["cargo_mass_kg"] == 0
    assert p["initially_spilled_product_ids"] == ["b"]
    assert p["inventory_totals"]["bin_count"] == 3
    assert p["inventory_totals"]["product_count"] == 3
    assert p["inventory_totals"]["cargo_mass_kg"] == math.fsum([.1,.2,.4])
    assert p["product_mass_ledger"]["c"]["native_collection"] == "inventory_products"
    assert n["source_template_provenance"]["mass"] == native(saved)["mass_provenance"]
    assert "loaded_tote_total_mass_kg" not in p
    stripped = copy.deepcopy(result)
    native(stripped)["mass_provenance"] = native(saved)["mass_provenance"]
    native(stripped).pop("source_template_provenance")
    assert stripped == saved  # includes actual masses, geometry, goals and predicates
    n["products"][0]["mass_kg"] = 99
    assert native(original)["products"][0]["mass_kg"] == .1


def test_idempotence_preserves_first_history_and_recomputes_after_final_counts_change():
    result = prepare_mass_provenance(fixture())
    assert prepare_mass_provenance(result) == result
    historical = copy.deepcopy(native(result)["source_template_provenance"])
    native(result)["products"].pop()
    native(result)["bins"][0]["expected_product_ids"] = ["a"]
    refreshed = prepare_mass_provenance(result)
    assert native(refreshed)["mass_provenance"]["bin_mass_ledger"]["old"]["gross_mass_kg"] == 2.1
    assert native(refreshed)["source_template_provenance"] == historical
    assert prepare_mass_provenance(refreshed) == refreshed


def test_no_legacy_summary_is_invented_and_existing_source_history_is_not_replaced():
    scene = fixture()
    native(scene).pop("mass_provenance")
    result = prepare_mass_provenance(scene)
    assert "source_template_provenance" not in native(result)
    assert prepare_mass_provenance(result) == result
    native(scene)["source_template_provenance"] = {"mass": {"note": "first history"}, "other": [1,2]}
    native(scene)["mass_provenance"] = {"note": "later stale source alias"}
    result = prepare_mass_provenance(scene)
    assert native(result)["source_template_provenance"] == native(scene)["source_template_provenance"]


def test_either_owner_authority_is_supported_but_known_disagreement_is_not():
    scene = fixture()
    for b in native(scene)["bins"]:
        b.pop("expected_product_ids")
    result = prepare_mass_provenance(scene)
    assert native(result)["mass_provenance"]["bin_mass_ledger"]["old"]["product_ids"] == ["a","b"]
    scene = fixture()
    for group in ("products", "inventory_products"):
        for p in native(scene)[group]:
            p.pop("belongs_to")
    result = prepare_mass_provenance(scene)
    assert native(result)["mass_provenance"]["product_mass_ledger"]["c"]["owner_bin_id"] == "other"
    assert "belongs_to" not in native(result)["products"][0]  # derived metadata only


@pytest.mark.parametrize("mutate,match", [
    (lambda n: n["bins"].append(copy.deepcopy(n["bins"][0])), "duplicate native inventory ID"),
    (lambda n: n["inventory_products"].append(copy.deepcopy(n["products"][0])), "duplicate native inventory ID"),
    (lambda n: n["products"][0].update(id="old"), "duplicate native inventory ID"),
    (lambda n: n["products"][1].update(prim_path="/Goods/a"), "duplicate native inventory prim_path"),
    (lambda n: n["bins"][0]["expected_product_ids"].append("missing"), "unknown product"),
    (lambda n: n["bins"][0]["expected_product_ids"].append("a"), "duplicate expected product"),
    (lambda n: n["bins"][1]["expected_product_ids"].append("a"), "conflicting expected bin owners"),
    (lambda n: n["products"][0].update(belongs_to="unknown"), "unknown owner bin"),
    (lambda n: n["products"][0].update(belongs_to="other"), "conflicting belongs_to and expected owners"),
    (lambda n: n["bins"][0].update(expected_product_ids=["a"]), "differs from registered product ownership"),
    (lambda n: (n["products"][0].pop("belongs_to"),n["bins"][0].update(expected_product_ids=["b"])), "owner is unknown"),
    (lambda n: n["products"][0].update(belongs_to=None), "canonical string ID"),
    (lambda n: n["products"][0].update(initially_spilled="false"), "must be a boolean"),
    (lambda n: n["bins"][0].update(expected_product_ids="a,b"), "must be a list"),
    (lambda n: n.update(products={"a":n["products"][0]}), "list of item objects"),
    (lambda n: n.update(bins=[]), "at least one bin"),
    (lambda n: n.pop("products"), "requires products"),
    (lambda n: n.update(source_template_provenance=[]), "source_template_provenance must be an object"),
    (lambda n: n.update(source_template_provenance={"mass":None}), "source_template_provenance.mass must be an object"),
    (lambda n: n.update(mass_provenance=None), "mass_provenance must be an object"),
])
def test_bad_roster_fails_closed_without_partial_mutation(mutate, match):
    scene = fixture()
    mutate(native(scene))
    before = copy.deepcopy(scene)
    with pytest.raises(ValueError, match=match):
        prepare_mass_provenance(scene)
    assert scene == before


@pytest.mark.parametrize("mass", [None, "2.0", True, 0, -1, float("nan"), float("inf"), 10**400])
def test_unknown_nonphysical_and_nonfinite_mass_fail_closed(mass):
    scene = fixture()
    native(scene)["products"][0]["mass_kg"] = mass
    with pytest.raises(ValueError, match="finite positive authored mass"):
        prepare_mass_provenance(scene)


def test_mass_total_overflow_rejected_and_order_deterministic():
    scene = fixture()
    for item in native(scene)["bins"]:
        item["mass_kg"] = 1e308
    with pytest.raises(ValueError, match="mass total overflows"):
        prepare_mass_provenance(scene)
    scene = fixture()
    baseline = native(prepare_mass_provenance(scene))["mass_provenance"]
    for group in ("bins", "products", "inventory_products"):
        native(scene)[group].reverse()
    for b in native(scene)["bins"]:
        b["expected_product_ids"].reverse()
    assert native(prepare_mass_provenance(scene))["mass_provenance"] == baseline
    json.dumps(baseline, allow_nan=False)


@pytest.mark.parametrize("scene", [None, {"task":None}, {"task":{"id":"logistics_sorting"}}])
def test_wrong_or_unknown_task_is_rejected(scene):
    with pytest.raises(ValueError, match="requires a tote_exchange"):
        prepare_mass_provenance(scene)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("seed", [42, 20261025])
def test_real_final_short_and_full_rosters_match_item_masses_without_physical_edits(full, seed):
    from fede.eal.scenes.tote import sample_scene
    from fede.eal.scenes.tote_full_shelf import prepare_full_shelf_spec
    scene = sample_scene(seed=seed, profile="randomized", split="test")
    if full:
        scene = prepare_full_shelf_spec(scene)
    saved = copy.deepcopy(scene)
    result = prepare_mass_provenance(scene)
    n = native(result); p = n["mass_provenance"]
    assert scene == saved
    for field in ("bins", "products", "inventory_products", "task_spec"):
        assert n[field] == native(saved)[field]
    assert result["entities"] == saved["entities"]
    for bin_id, row in p["bin_mass_ledger"].items():
        product_rows = [item for group in ("products", "inventory_products") for item in n[group] if item["belongs_to"] == bin_id]
        assert row["product_ids"] == sorted(item["id"] for item in product_rows)
        assert row["cargo_mass_kg"] == math.fsum(item["mass_kg"] for item in sorted(product_rows,key=lambda r:r["id"]))
    assert p["inventory_totals"]["product_count"] == len(n["products"])+len(n["inventory_products"])
    assert p["inventory_totals"]["bin_count"] == (16 if full else 11)
    assert prepare_mass_provenance(result) == result
