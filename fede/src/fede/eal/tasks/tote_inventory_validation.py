"""CPU checks for recorded native tote inventory snapshots, never task scoring."""

from __future__ import annotations

import math
from collections.abc import Mapping

from .tote_exchange import _inside, _vec


def validate_dense_native_snapshot(
    manifest,
    snapshot,
    *,
    max_displacement_m=0.06,
    max_linear_speed_m_s=0.025,
    max_angular_speed_rad_s=0.05,
    containment_tolerance_m=0.002,
):
    """Check every task and inventory body, plus each parcel's own source tote.

    ``snapshot`` is either the native ``body_states`` mapping or a report with
    that field. Values use ``position_xyz``, ``rotation_wxyz``, and native linear
    and angular velocity vectors. This validates supplied measurements; it does
    not assert that the source was native, a robot succeeded, or replay passed.
    """
    errors, normalized, displacements, containment = [], {}, {}, {}
    if not isinstance(snapshot, Mapping):
        raise TypeError("snapshot must contain a native body-state mapping")
    states = snapshot.get("body_states", snapshot)
    if not isinstance(states, Mapping):
        raise TypeError("snapshot must contain a native body-state mapping")
    all_products = manifest["products"] + manifest.get("inventory_products", [])
    entities = manifest["bins"] + all_products
    if len({x["id"] for x in entities}) != len(entities):
        errors.append("duplicate manifest body identity")
    for item in entities:
        identity = item["id"]
        try:
            state = states[identity]
            position = _vec(state.get("position_xyz", state.get("position")))
            if "rotation_wxyz" in state:
                w, x, y, z = _vec(state["rotation_wxyz"], 4)
                quaternion = (x, y, z, w)
            else:
                quaternion = _vec(state["quaternion_xyzw"], 4)
            norm = math.sqrt(sum(x * x for x in quaternion))
            if not 0.99 <= norm <= 1.01:
                raise ValueError("native quaternion is not normalized")
            velocity = _vec(state.get("linear_velocity_xyz", state.get("linear_velocity")))
            angular = _vec(state.get("angular_velocity_xyz", state.get("angular_velocity")))
            displacement = math.dist(position, _vec(item["position_xyz"]))
            displacements[identity] = displacement
            if displacement > max_displacement_m:
                errors.append(f"{identity}: drift {displacement:.4f} m")
            if math.sqrt(sum(x * x for x in velocity)) > max_linear_speed_m_s:
                errors.append(identity + ": linear velocity did not settle")
            if math.sqrt(sum(x * x for x in angular)) > max_angular_speed_rad_s:
                errors.append(identity + ": angular velocity did not settle")
            normalized[identity] = {"position": position, "quaternion_xyzw": quaternion}
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f"{identity}: incomplete or invalid native state: {exc}")
    for product in all_products:
        identity, bin_id = product["id"], product["belongs_to"]
        try:
            inside = _inside(
                normalized[identity],
                normalized[bin_id],
                {"half_extents": product["half_extents_xyz"]},
                manifest["bin_geometry"][bin_id],
                containment_tolerance_m,
            )
            containment[identity] = {
                "contained": inside,
                "expected_tote_id": bin_id,
                "inventory_product": identity not in {p["id"] for p in manifest["products"]},
            }
            if not inside:
                errors.append(f"{identity}: outside its source tote {bin_id}")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f"{identity}: native containment unavailable: {exc}")
    return {
        "schema": "fede.eal.native_tote_inventory_snapshot_validation.v1",
        "passed": not errors,
        "errors": errors,
        "body_count": len(entities),
        "observed_body_count": len(normalized),
        "task_parcel_count": len(manifest["products"]),
        "inventory_parcel_count": len(manifest.get("inventory_products", [])),
        "body_displacements_m": displacements,
        "product_containment": containment,
        "thresholds": {
            "max_displacement_m": max_displacement_m,
            "max_linear_speed_m_s": max_linear_speed_m_s,
            "max_angular_speed_rad_s": max_angular_speed_rad_s,
            "containment_tolerance_m": containment_tolerance_m,
        },
        "task_success_evaluated": False,
        "native_source_attested_by_this_helper": False,
        "scope": "recorded_snapshot_geometry_and_velocity_only",
    }
