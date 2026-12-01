"""Offline inventory conservation/event audit for sealed native EaL streams."""

from __future__ import annotations

import math

from .tote_exchange import _inside, _vec


def _bodies(row):
    world = row["world_fact"]
    task = world["tote_exchange"]
    return {**task["bins"], **task["products"], **world.get("inventory_products", {})}


def _state(body):
    position = _vec(body["position"])
    quaternion = _vec(body["quaternion_xyzw"], 4)
    if not 0.99 <= math.sqrt(sum(q * q for q in quaternion)) <= 1.01:
        raise ValueError("quaternion not normalized")
    _vec(body["linear_velocity"])
    _vec(body["angular_velocity"])
    return {"position": position, "quaternion_xyzw": quaternion}


def audit_inventory_stream(manifest, observations, recorded_events=()):
    """Audit all bodies and derive drop/recovery events for all 32 parcels.

    Derived events are separate audit evidence. A missing original EaL drop or
    recovery event is reported; this function never edits or reseals a bundle.
    """
    bins = manifest["bins"]
    task_products = manifest["products"]
    inventory = manifest.get("inventory_products", [])
    products = task_products + inventory
    expected = {x["id"] for x in bins + products}
    task_ids = {p["id"] for p in task_products}
    inventory_ids = {p["id"] for p in inventory}
    errors = []
    frames = []
    events = []
    missing_events = []
    previous = {}
    ever_dropped = set()
    initial_outside = []
    last_time = last_tick = None
    if len(expected) != len(bins) + len(products):
        errors.append("duplicate declared body identity")
    if not observations:
        errors.append("no native observation samples")
    for index, row in enumerate(observations):
        tick = row.get("local_tick", row.get("physics_tick"))
        time = row.get("sim_time")
        frame_errors = []
        try:
            if not isinstance(time, (int, float)) or not math.isfinite(time):
                raise ValueError("nonfinite sample time")
            if not isinstance(tick, int) or tick < 0:
                raise ValueError("invalid sample tick")
            if last_time is not None and (
                time <= last_time or tick <= last_tick or time - last_time > 0.100001
            ):
                frame_errors.append("noncausal or incomplete inventory sampling interval")
            last_time, last_tick = time, tick
            world = row["world_fact"]
            task = world["tote_exchange"]
            bodies = _bodies(row)
            if set(task["bins"]) != {b["id"] for b in bins}:
                frame_errors.append("native tote identity coverage mismatch")
            if set(task["products"]) != task_ids:
                frame_errors.append("native task parcel coverage mismatch")
            if set(world.get("inventory_products", {})) != inventory_ids:
                frame_errors.append("native non-target parcel coverage mismatch")
            if set(bodies) != expected:
                frame_errors.append("native 43-body coverage mismatch")
            if {"inventory_products", "world_fact", "tote_exchange", "bins", "products"} & set(
                row.get("robot_observable", {})
            ):
                frame_errors.append("privileged cargo state leaked into robot observable")
            normalized = {}
            for identity in sorted(expected):
                try:
                    normalized[identity] = _state(bodies[identity])
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    frame_errors.append(f"{identity}: {exc}")
            containment = {}
            for product in products:
                identity, owner = product["id"], product["belongs_to"]
                try:
                    inside = _inside(
                        normalized[identity],
                        normalized[owner],
                        {"half_extents": product["half_extents_xyz"]},
                        manifest["bin_geometry"][owner],
                        0.002,
                    )
                    containment[identity] = {
                        "contained": inside,
                        "belongs_to": owner,
                        "scope": "task" if identity in task_ids else "inventory",
                    }
                    if index == 0 and not inside:
                        initial_outside.append(identity)
                    transition = (
                        "drop"
                        if not inside and previous.get(identity, True)
                        else "product_recovered"
                        if inside and previous.get(identity, True) is False
                        else None
                    )
                    if transition:
                        event = {
                            "kind": transition,
                            "entity_id": identity,
                            "scope": containment[identity]["scope"],
                            "expected_tote_id": owner,
                            "sample_id": row["sample_id"],
                            "local_tick": tick,
                            "physics_tick": row["physics_tick"],
                            "sim_time": time,
                            "source": "offline_native_inventory_readback_audit",
                            "initial_sample": index == 0,
                        }
                        events.append(event)
                        if transition == "drop":
                            ever_dropped.add(identity)
                        matched = any(
                            e.get("kind") == transition
                            and identity in e.get("entities", [])
                            and e.get("start_tick") == tick
                            for e in recorded_events
                        )
                        if not matched:
                            missing_events.append(event)
                    previous[identity] = inside
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    frame_errors.append(f"{identity}: containment unavailable: {exc}")
            frames.append(
                {
                    "sample_id": row["sample_id"],
                    "local_tick": tick,
                    "physics_tick": row["physics_tick"],
                    "sim_time": time,
                    "expected_body_count": len(expected),
                    "observed_valid_body_count": len(normalized),
                    "expected_goods_count": len(products),
                    "observed_goods_count": len(containment),
                    "product_containment": containment,
                    "all_goods_in_owner": all(x["contained"] for x in containment.values())
                    and len(containment) == len(products),
                    "readback_valid": not frame_errors,
                    "errors": frame_errors,
                }
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            frame_errors.append(str(exc))
            frames.append(
                {"sample_id": row.get("sample_id"), "readback_valid": False, "errors": frame_errors}
            )
        errors.extend(f"sample {index}: {e}" for e in frame_errors)
    final_outside = sorted(
        identity for identity in task_ids | inventory_ids if previous.get(identity) is not True
    )
    if initial_outside:
        errors.append("initial parcels outside their declared source totes")
    if missing_events:
        errors.append(
            "drop/recovery transitions missing from original EaL events, including non-target goods"
        )
    if final_outside:
        errors.append("parcels remain outside their declared owner at the final sample")
    return {
        "schema": "fede.eal.native_tote_inventory_stream_audit.v1",
        "passed": not errors,
        "errors": errors,
        "sample_count": len(observations),
        "expected_body_count": len(expected),
        "task_goods_count": len(task_products),
        "non_target_goods_count": len(inventory),
        "total_goods_count": len(products),
        "all_frames_have_complete_finite_body_readback": all(f["readback_valid"] for f in frames)
        and bool(frames),
        "initial_outside_product_ids": initial_outside,
        "ever_dropped_product_ids": sorted(ever_dropped),
        "final_outside_product_ids": final_outside,
        "derived_inventory_events": events,
        "original_eal_missing_inventory_events": missing_events,
        "frames": frames,
        "task_success_evaluated": False,
        "scope": "all-native-inventory-readback-and-event-coverage; separate from task outcome",
    }


def compare_inventory_replay(manifest, source_rows, replay_rows):
    """Independently compare all 43 bodies at each source/replay action boundary."""
    errors = []
    worst = {
        key: {"value": 0.0, "body_id": None, "sample_index": None}
        for key in ("position_m", "angle_rad", "linear_velocity_m_s", "angular_velocity_rad_s")
    }
    tolerances = {
        "position_m": 0.002,
        "angle_rad": 0.004,
        "linear_velocity_m_s": 0.02,
        "angular_velocity_rad_s": 0.02,
    }
    expected = {
        item["id"]
        for item in manifest["bins"] + manifest["products"] + manifest.get("inventory_products", [])
    }
    if len(source_rows) != len(replay_rows):
        errors.append("source/replay observation count differs")
    for index, (left, right) in enumerate(zip(source_rows, replay_rows)):
        try:
            if left["local_tick"] != right["local_tick"]:
                errors.append(f"action boundary differs at {index}")
            a, b = _bodies(left), _bodies(right)
            if set(a) != expected or set(b) != expected:
                errors.append(f"incomplete replay inventory at {index}")
                continue
            for identity in sorted(expected):
                aa, bb = a[identity], b[identity]
                qa, qb = _vec(aa["quaternion_xyzw"], 4), _vec(bb["quaternion_xyzw"], 4)
                dot = abs(sum(x * y for x, y in zip(qa, qb))) / (
                    math.sqrt(sum(x * x for x in qa)) * math.sqrt(sum(x * x for x in qb))
                )
                metrics = {
                    "position_m": math.dist(_vec(aa["position"]), _vec(bb["position"])),
                    "angle_rad": 2 * math.acos(min(1.0, max(0.0, dot))),
                    "linear_velocity_m_s": math.dist(
                        _vec(aa["linear_velocity"]), _vec(bb["linear_velocity"])
                    ),
                    "angular_velocity_rad_s": math.dist(
                        _vec(aa["angular_velocity"]), _vec(bb["angular_velocity"])
                    ),
                }
                for metric, value in metrics.items():
                    if value > worst[metric]["value"]:
                        worst[metric] = {"value": value, "body_id": identity, "sample_index": index}
                    if value > tolerances[metric]:
                        errors.append(
                            f"{identity} sample {index}: {metric}={value:.6g} exceeds {tolerances[metric]}"
                        )
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            errors.append(f"sample {index}: {exc}")
    return {
        "schema": "fede.eal.native_tote_inventory_replay_audit.v1",
        "passed": not errors,
        "errors": errors,
        "body_count": len(expected),
        "source_samples": len(source_rows),
        "replay_samples": len(replay_rows),
        "compared_body_samples": min(len(source_rows), len(replay_rows)) * len(expected),
        "tolerances": tolerances,
        "worst_drift": worst,
        "scope": "all-inventory-measured-pair-only; not general determinism proof",
    }
