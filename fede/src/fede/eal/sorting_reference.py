"""Deterministic full-inventory reference queues from frozen support graphs.

This validates only the declared pickup order. It neither changes inventory nor
proves native grasp feasibility, stability, policy success or replay equivalence.
"""
from __future__ import annotations

from collections.abc import Mapping

from .schema import sha256

PROCEDURAL_SCHEMA = "fede.eal.scene_spec.v1"
STATIC_SCHEMA = "fede.eal.static_scene_spec.v1"
ALGORITHM = "stable_dependency_first_original_inventory_v1"


def _ids(value, name):
    if (not isinstance(value, list) or not value
            or any(not isinstance(item, str) or not item for item in value)
            or len(value) != len(set(value))):
        raise ValueError(name + " must be an explicit nonempty array of unique parcel IDs")
    return value[:]


def build_reference_order(spec, runtime_inventory):
    """Return auditable order evidence without mutating inputs or running controls.

    Each parcel is visited in the frozen inventory order, after recursively
    visiting the parcels it supports. Children retain the same frozen order.
    Thus every upper parcel precedes its support, even for multi-level stacks.
    Legacy inputs without a packing graph retain their exact runtime dict order.
    """
    if not isinstance(spec, Mapping) or not isinstance(runtime_inventory, Mapping):
        raise TypeError("reference ordering requires a scene spec and the actual runtime object mapping")
    runtime_ids = _ids(list(runtime_inventory), "runtime inventory")
    schema = spec.get("schema")
    if schema not in {PROCEDURAL_SCHEMA, STATIC_SCHEMA, None} or (schema is None and spec):
        raise ValueError("unknown scene schema cannot select a reference-order compatibility path")
    task = spec.get("task", {})
    if not isinstance(task, Mapping) or task.get("id") not in {None, "logistics_sorting"}:
        raise ValueError("reference order requires the logistics_sorting task")
    inventory = spec.get("inventory", {})
    if not isinstance(inventory, Mapping):
        raise TypeError("inventory must be an object")
    targets = _ids(inventory.get("target_entity_ids"), "target_entity_ids") if schema else None
    if targets is not None and set(targets) != set(runtime_ids):
        raise ValueError("frozen target inventory differs from the actual runtime inventory")
    binding = spec.get("task_binding", {})
    if not isinstance(binding, Mapping):
        raise TypeError("task_binding must be an object")
    packing = binding.get("packing")
    if "packing" not in binding:
        if schema == PROCEDURAL_SCHEMA:
            raise ValueError("procedural reference is missing its frozen packing support graph")
        return {"schema": "fede.eal.sorting_reference_order.v1", "algorithm": "legacy_runtime_mapping_order_v1",
                "packing_proof_status": "not_available", "order": runtime_ids,
                "order_sha256": sha256(runtime_ids), "target_entity_ids": targets,
                "runtime_inventory_sha256": sha256(sorted(runtime_ids)), "support_graph": None,
                "support_graph_sha256": None, "packing_sha256": None, "inventory_count": len(runtime_ids),
                "reason": "legacy/static input has no packing graph; original entry order preserved",
                "native_feasibility_verified": False, "state_mutation": False}
    if (not isinstance(packing, Mapping) or packing.get("schema") != "fede.eal.sorting_packing.v1"
            or not isinstance(packing.get("parcels"), Mapping)):
        raise ValueError("packing must contain the frozen parcel support graph")
    if targets is None:
        raise ValueError("packing graph requires an explicit frozen target inventory")
    parcels = packing["parcels"]
    if set(parcels) != set(targets):
        raise ValueError("packing support graph differs from the complete frozen inventory")
    if "feed_bed" in parcels:
        raise ValueError("feed_bed is a fixed support, not a parcel")
    children = {identity: [] for identity in targets}
    graph = {"nodes": targets[:], "fixed_supports": ["feed_bed"], "edges": []}
    for identity in targets:
        row = parcels[identity]
        if not isinstance(row, Mapping) or not isinstance(row.get("support_entity_id"), str):
            raise TypeError("parcel support is missing: " + identity)
        support = row["support_entity_id"]
        if support not in children and support != "feed_bed":
            raise ValueError("unknown parcel support: " + identity + " -> " + support)
        if support == identity:
            raise ValueError("parcel support graph contains a self cycle: " + identity)
        graph["edges"].append({"upper": identity, "support": support})
        if support in children:
            children[support].append(identity)
    states, order = {}, []
    for root in targets:
        stack = [(root, False)]
        while stack:
            identity, complete = stack.pop()
            if complete:
                states[identity] = "done"
                order.append(identity)
            elif states.get(identity) == "active":
                raise ValueError("parcel support graph contains a cycle: " + identity)
            elif states.get(identity) != "done":
                states[identity] = "active"
                stack.append((identity, True))
                stack.extend((child, False) for child in reversed(children[identity]))
    # A declared support is singular, but keep the output invariant explicit.
    if len(order) != len(targets) or set(order) != set(targets):
        raise ValueError("reference queue did not preserve every selected parcel exactly once")
    return {"schema": "fede.eal.sorting_reference_order.v1", "algorithm": ALGORITHM,
            "packing_proof_status": "passed", "order": order, "order_sha256": sha256(order),
            "target_entity_ids": targets, "runtime_inventory_sha256": sha256(sorted(runtime_ids)),
            "support_graph": graph, "support_graph_sha256": sha256(graph), "packing_sha256": sha256(packing),
            "inventory_count": len(targets), "native_feasibility_verified": False, "state_mutation": False}
