"""Mass accounting for the final authored tote inventory, without physics edits.

Ownership is a registration relationship. A product marked ``initially_spilled``
still belongs to its original bin; this ledger does not measure that bin's
current supported, grasped, or attached payload.
"""
from __future__ import annotations

import copy
import math


MASS_PROVENANCE_SCHEMA = "fede.eal.tote_mass_provenance.v1"


def _identity(value, where):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{where} requires a nonempty canonical string ID")
    return value


def _mass(item, where):
    value = item.get("mass_kg")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.mass_kg requires a finite positive authored mass")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{where}.mass_kg requires a finite positive authored mass") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{where}.mass_kg requires a finite positive authored mass")
    return value


def _rows(native, name, *, required=False):
    if name not in native and required:
        raise ValueError(f"native mass inventory requires {name}")
    rows = native.get(name, [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"native {name} must be a list of item objects")
    return rows


def _total(values):
    try:
        result = math.fsum(values)
    except OverflowError as exc:
        raise ValueError("authored inventory mass total overflows") from exc
    if not math.isfinite(result):
        raise ValueError("authored inventory mass total must be finite")
    return result


def prepare_mass_provenance(spec):
    """Return a detached spec with final item-based mass metadata.

    ``task_binding.native_manifest`` is the authority. Every product in
    ``products`` or ``inventory_products`` must have one known owner through its
    ``belongs_to`` or a bin's ``expected_product_ids``. If both relationships
    identify an owner they must agree. A bin's expected-product list, when
    present, is its complete frozen ownership census, including spilled goods.
    No item, goal, geometry, mass or predicate is changed. The first legacy mass
    summary is retained separately as history.
    """
    if (not isinstance(spec, dict) or not isinstance(spec.get("task"), dict)
            or spec["task"].get("id") != "tote_exchange"):
        raise ValueError("mass provenance requires a tote_exchange scene spec")
    result = copy.deepcopy(spec)
    binding = result.get("task_binding")
    if not isinstance(binding, dict) or not isinstance(binding.get("native_manifest"), dict):
        raise ValueError("mass provenance requires task_binding.native_manifest")
    native = binding["native_manifest"]
    bins = {}
    products = {}
    product_collections = {}
    masses = {}
    identities = set()
    prim_paths = set()
    for collection in ("bins", "products", "inventory_products"):
        for item in _rows(native, collection, required=collection != "inventory_products"):
            ident = _identity(item.get("id"), f"native {collection} item")
            if ident in identities:
                raise ValueError(f"duplicate native inventory ID: {ident}")
            identities.add(ident)
            # Distinct names cannot count the same physical rigid root twice.
            if "prim_path" in item:
                path = _identity(item["prim_path"], f"{ident}.prim_path")
                if path in prim_paths:
                    raise ValueError(f"duplicate native inventory prim_path: {path}")
                prim_paths.add(path)
            masses[ident] = _mass(item, ident)
            if collection == "bins":
                bins[ident] = item
            else:
                products[ident] = item
                product_collections[ident] = collection
    if not bins:
        raise ValueError("native mass inventory requires at least one bin")

    expected_owner = {}
    for bin_id, item in bins.items():
        if "expected_product_ids" not in item:
            continue
        expected = item["expected_product_ids"]
        if not isinstance(expected, list):
            raise ValueError(f"{bin_id}.expected_product_ids must be a list")
        seen = set()
        for product_id in expected:
            product_id = _identity(product_id, f"{bin_id}.expected_product_ids")
            if product_id not in products:
                raise ValueError(f"{bin_id} expects unknown product: {product_id}")
            if product_id in seen:
                raise ValueError(f"duplicate expected product in {bin_id}: {product_id}")
            seen.add(product_id)
            if product_id in expected_owner:
                raise ValueError(f"product has conflicting expected bin owners: {product_id}")
            expected_owner[product_id] = bin_id

    owners = {}
    for product_id, item in products.items():
        registered = None
        if "belongs_to" in item:
            registered = _identity(item["belongs_to"], f"{product_id}.belongs_to")
            if registered not in bins:
                raise ValueError(f"{product_id} has unknown owner bin: {registered}")
        expected = expected_owner.get(product_id)
        if registered is not None and expected is not None and registered != expected:
            raise ValueError(f"product has conflicting belongs_to and expected owners: {product_id}")
        owner = registered if registered is not None else expected
        if owner is None:
            raise ValueError(f"product owner is unknown: {product_id}")
        if "initially_spilled" in item and not isinstance(item["initially_spilled"], bool):
            raise ValueError(f"{product_id}.initially_spilled must be a boolean")
        owners[product_id] = owner
    for bin_id, item in bins.items():
        if "expected_product_ids" in item:
            actual = {p for p, owner in owners.items() if owner == bin_id}
            if actual != set(item["expected_product_ids"]):
                raise ValueError(f"{bin_id}.expected_product_ids differs from registered product ownership")

    product_ledger = {}
    for ident in sorted(products):
        item = products[ident]
        product_ledger[ident] = {
            "mass_kg": masses[ident],
            "owner_bin_id": owners[ident],
            "native_collection": product_collections[ident],
            "initially_spilled": item.get("initially_spilled", False),
        }
    bin_ledger = {}
    for ident in sorted(bins):
        product_ids = sorted(p for p, owner in owners.items() if owner == ident)
        cargo = _total(masses[p] for p in product_ids)
        bin_ledger[ident] = {
            "empty_mass_kg": masses[ident],
            "cargo_mass_kg": cargo,
            "gross_mass_kg": _total([masses[ident], cargo]),
            "product_ids": product_ids,
            "initially_spilled_product_ids": [p for p in product_ids if products[p].get("initially_spilled", False)],
        }
    empty_total = _total(masses[ident] for ident in sorted(bins))
    cargo_total = _total(masses[ident] for ident in sorted(products))
    provenance = {
        "schema": MASS_PROVENANCE_SCHEMA,
        "source": "authored_native_item_masses",
        "measured_real": False,
        "native_mass_readback": False,
        "mass_unit": "kg",
        "cargo_semantics": "registered_owner_inventory_not_runtime_payload",
        "scope": "all native bins, products and inventory_products; excludes robot, fixtures and clutter",
        "bin_mass_ledger": bin_ledger,
        "product_mass_ledger": product_ledger,
        "initially_spilled_product_ids": [p for p in sorted(products) if products[p].get("initially_spilled", False)],
        "inventory_totals": {
            "bin_count": len(bins),
            "product_count": len(products),
            "empty_bin_mass_kg": empty_total,
            "cargo_mass_kg": cargo_total,
            "gross_mass_kg": _total([empty_total, cargo_total]),
        },
    }
    historical = native.get("source_template_provenance", {})
    if not isinstance(historical, dict):
        raise ValueError("native.source_template_provenance must be an object")
    if "mass" in historical and not isinstance(historical["mass"], dict):
        raise ValueError("native.source_template_provenance.mass must be an object")
    if "mass_provenance" in native:
        previous = native["mass_provenance"]
        if not isinstance(previous, dict):
            raise ValueError("native.mass_provenance must be an object")
        if previous.get("schema") != MASS_PROVENANCE_SCHEMA and "mass" not in historical:
            historical["mass"] = copy.deepcopy(previous)
            native["source_template_provenance"] = historical
    native["mass_provenance"] = provenance
    return result
