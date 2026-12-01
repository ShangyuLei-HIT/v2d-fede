"""Physical tote-exchange judgement; no simulator or policy code is executed.

The input is the same observation stream recorded by EaL.  All geometry and
contacts live in ``world_fact.tote_exchange``; this evaluator never copies
privileged facts into ``robot_observable``.  Missing samples cannot establish
success.  Native execution/replay validation is a separate adapter gate.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Iterable, Mapping
from typing import Any

from ..detectors import make_event
from ..schema import sha256

TASK_VERSION = "tote_exchange_v1"
TOTE_VARIANTS = {
    "base": {"name": "Designated storage slot tote exchange", "augmentations": []},
    "narrow_aisle": {
        "name": "Narrow aisle tote exchange",
        "augmentations": ["restricted_carry_clearance", "offset_spare_stack"],
    },
    "lookalike_occlusion": {
        "name": "Occluded slot with similar totes",
        "augmentations": ["lookalike_loaded_tote", "occluded_slot_label"],
    },
    "spill_recovery": {
        "name": "Multiple product spill and scanner recovery",
        "augmentations": ["multiple_loose_products", "recoverable_scanner_rejection"],
    },
}


def get_task_spec(task_id: str = "tote_exchange", *, variant: str = "base") -> dict[str, Any]:
    """Return a fresh spec. Scene exporters must bind measured regions/geometry.

    The default regions are deliberately unset: scoring an unbound scene must
    fail closed instead of silently using another scene's coordinates.
    """
    if task_id not in {"tote_exchange", TASK_VERSION}:
        raise ValueError(f"unknown EaL task: {task_id}")
    if variant not in TOTE_VARIANTS:
        raise ValueError(f"unknown tote-exchange variant: {variant}")
    return {
        "schema": "fede.eal.task.v1",
        "task_id": "tote_exchange",
        "task_version": TASK_VERSION,
        "variant": variant,
        **copy.deepcopy(TOTE_VARIANTS[variant]),
        "goal": {
            "slot_id": "target_slot",
            "old_bin_id": "loaded_tote",
            "destination_id": "old_tote_destination",
            "reserve_id": "spare_stack",
            "terminal_id": "terminal",
            "spare_bin_ids": [f"spare_tote_{i:02d}" for i in range(1, 4)],
            "product_ids": [f"product_{i:02d}" for i in range(1, 5)],
        },
        "regions": {},
        "bin_geometry": {},
        "product_geometry": {},
        "thresholds": {
            "settle_seconds": 1.0,
            "max_sample_gap_seconds": 0.1,
            "max_linear_speed_m_s": 0.02,
            "max_angular_speed_rad_s": 0.05,
            "max_tilt_rad": math.radians(5),
            "max_slot_yaw_error_rad": math.radians(5),
            "min_carry_distance_m": 0.10,
            "containment_tolerance_m": 0.002,
        },
        "required_robot_capabilities": ["mobile_base", "dual_arm", "bimanual_grasp"],
        "evidence_contract": "fede.eal.tote_exchange.world.v1",
        "acceptance_status": "native_validation_pending",
        "recovery_policy": {
            "product_drop": "recoverable_until_damaged_or_unreachable",
            "wrong_tote": "recoverable",
            "scan_rejected": "recoverable",
            "unstable_placement": "recoverable",
            "robot_fall": "terminal_policy_failure",
            "nonfinite_or_missing_state": "infrastructure_incomplete",
        },
    }


def list_tasks() -> list[dict[str, Any]]:
    return [get_task_spec(variant=variant) for variant in TOTE_VARIANTS]


def validate_scene_binding(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Check measured scene metadata against the task without simulating it.

    This gate checks authored geometry only. It intentionally makes no claims
    about physical support, settled stability, robot reach, or task success.
    """
    targets = manifest.get("task_spec", {}).get("goal", {}).get("targets") if isinstance(manifest.get("task_spec"), Mapping) else None
    if targets:
        from ..scenes.tote_full_shelf import full_shelf_binding_report

        errors = full_shelf_binding_report(manifest)["errors"][:]
        for target in targets:
            projected = copy.deepcopy(dict(manifest))
            projected["task_spec"]["goal"] = copy.deepcopy(target)
            projected["products"] = [p for p in manifest["products"] if p["id"] in target["product_ids"]]
            errors.extend(f"{target['slot_id']}: {reason}"
                          for reason in validate_scene_binding(projected)["errors"])
        return {"schema": "fede.eal.scene_task_binding_validation.v1",
                "scope": "authored_scene_task_geometry_only", "valid": not errors,
                "variant": manifest.get("variant"), "errors": errors,
                "native_execution_verified": False, "native_task_validation": "pending"}
    errors: list[str] = []
    try:
        spec = manifest["task_spec"]
        if not isinstance(spec, Mapping) or spec.get("task_version") != TASK_VERSION:
            raise ValueError("missing or unsupported task_spec")
        if spec.get("variant") != manifest["variant"] or spec["variant"] not in TOTE_VARIANTS:
            raise ValueError("scene/task variant mismatch")
        bins = {item["id"]: item for item in manifest["bins"]}
        products = {item["id"]: item for item in manifest["products"]}
        if len(bins) != len(manifest["bins"]) or len(products) != len(manifest["products"]):
            raise ValueError("duplicate scene entity identity")
        goal = spec["goal"]
        if set(products) != set(goal["product_ids"]):
            raise ValueError("scene/task product inventory mismatch")
        if not {goal["old_bin_id"], *goal["spare_bin_ids"]}.issubset(bins):
            raise ValueError("scene/task tote inventory mismatch")
        for field in ("regions", "bin_geometry", "product_geometry"):
            if manifest[field] != spec[field]:
                raise ValueError(f"scene/task {field} differs")
        for region in (goal["slot_id"], goal["destination_id"]):
            volume = spec["regions"][region]
            _region_contains(volume["center_xyz"], volume)
        old = bins[goal["old_bin_id"]]
        initial_position = _vec(old["position_xyz"])
        region = spec["regions"][goal["slot_id"]]
        if not _region_contains(initial_position, region):
            raise ValueError("authored old tote is outside the designated slot")
        for product_id, product in products.items():
            for bin_id in [goal["old_bin_id"], *goal["spare_bin_ids"]]:
                tote = bins[bin_id]
                inside = _inside(
                    {"position": product["position_xyz"], "quaternion_xyzw": product["rotation_xyzw"]},
                    {"position": tote["position_xyz"], "quaternion_xyzw": tote["rotation_xyzw"]},
                    spec["product_geometry"][product_id], spec["bin_geometry"][bin_id],
                    spec["thresholds"]["containment_tolerance_m"],
                )
                if inside != (bin_id == goal["old_bin_id"]):
                    errors.append(f"authored containment mismatch: {product_id} / {bin_id}")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    return {"schema": "fede.eal.scene_task_binding_validation.v1",
            "scope": "authored_scene_task_geometry_only", "valid": not errors,
            "variant": manifest.get("variant"), "errors": errors,
            "native_execution_verified": False, "native_task_validation": "pending"}


def _vec(value: Any, size: int = 3) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"expected a finite vector of length {size}")
    if any(isinstance(x, bool) for x in value):
        raise ValueError("boolean is not a physical measurement")
    out = tuple(float(x) for x in value)
    if not all(math.isfinite(x) for x in out):
        raise ValueError("non-finite measurement")
    return out


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a finite numeric measurement")  # noqa: TRY004 -- invalid evidence uses the uniform ValueError contract
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite measurement")
    return value


def _norm(value: Iterable[float]) -> float:
    return math.sqrt(sum(x * x for x in value))


def _rotation(quaternion: Any) -> tuple[tuple[float, ...], ...]:
    x, y, z, w = _vec(quaternion, 4)
    norm = _norm((x, y, z, w))
    if not 0.99 <= norm <= 1.01:
        raise ValueError("invalid quaternion norm")
    x, y, z, w = (v / norm for v in (x, y, z, w))
    return (
        (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
        (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
        (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)),
    )


def _inside(product: Mapping[str, Any], tote: Mapping[str, Any],
            product_geometry: Mapping[str, Any], bin_geometry: Mapping[str, Any],
            tolerance: float) -> bool:
    """All eight oriented product bounds must fit inside the tote cavity."""
    p, b = _vec(product["position"]), _vec(tote["position"])
    pr, br = _rotation(product["quaternion_xyzw"]), _rotation(tote["quaternion_xyzw"])
    ph = _vec(product_geometry["half_extents"])
    bh = _vec(bin_geometry["interior_half_extents"])
    offset = _vec(bin_geometry.get("interior_center_local", [0, 0, 0]))
    if min(ph) <= 0 or min(bh) <= 0:
        raise ValueError("geometry extents must be positive")
    for signs in itertools.product((-1, 1), repeat=3):
        corner = [p[i] - b[i] + sum(pr[i][j] * ph[j] * signs[j] for j in range(3))
                  for i in range(3)]
        local = [sum(br[j][i] * corner[j] for j in range(3)) - offset[i] for i in range(3)]
        if any(abs(local[i]) > bh[i] + tolerance for i in range(3)):
            return False
    return True


def _region_frame(region: Mapping[str, Any]):
    """Explicit oriented regions use local extents; legacy regions stay world-aligned."""
    if "rotation_xyzw" not in region:
        return None, _number(region.get("yaw_rad", 0.0))
    rotation = _rotation(region["rotation_xyzw"])
    yaw = math.atan2(rotation[1][0], rotation[0][0])
    if "yaw_rad" in region:
        difference = yaw - _number(region["yaw_rad"])
        if abs(math.atan2(math.sin(difference), math.cos(difference))) > 1e-6:
            raise ValueError("region yaw differs from its explicit rotation")
    return rotation, yaw


def _region_contains(position: Any, region: Mapping[str, Any]) -> bool:
    position, center = _vec(position), _vec(region["center_xyz"])
    half = _vec(region["half_extents_xyz"])
    if min(half) <= 0:
        raise ValueError("placement center region extents must be positive")
    delta = [position[i] - center[i] for i in range(3)]
    rotation, _ = _region_frame(region)
    if rotation is not None:
        delta = [sum(rotation[j][i] * delta[j] for j in range(3)) for i in range(3)]
    return all(abs(delta[i]) <= half[i] for i in range(3))


def _placement(tote: Mapping[str, Any], region: Mapping[str, Any],
               support: str, thresholds: Mapping[str, Any], *, slot: bool) -> bool:
    rotation = _rotation(tote["quaternion_xyzw"])
    tilt = math.acos(max(-1.0, min(1.0, rotation[2][2])))
    yaw = math.atan2(rotation[1][0], rotation[0][0])
    _, region_yaw = _region_frame(region)
    yaw_error = abs(math.atan2(math.sin(yaw - region_yaw), math.cos(yaw - region_yaw)))
    return (
        _region_contains(tote["position"], region)
        and tote["support_id"] == support
        and not tote["held_by"]
        and _norm(_vec(tote["linear_velocity"])) <= thresholds["max_linear_speed_m_s"]
        and _norm(_vec(tote["angular_velocity"])) <= thresholds["max_angular_speed_rad_s"]
        and tilt <= thresholds["max_tilt_rad"]
        and (not slot or yaw_error <= thresholds["max_slot_yaw_error_rad"])
    )


def _elevation_home(world, *, require_guides_open=False):
    """Final platform state is measured independently of exchange receipts."""
    station = world["elevation_stations"]["shelf_lift"]
    if station.get("valid") is not True:
        raise ValueError("native elevation station state is unavailable or invalid")
    home = abs(_number(station["position_m"])) <= .02 and abs(_number(station["velocity_m_s"])) <= .01
    if require_guides_open:
        if type(station.get("guides_open")) is not bool or type(station.get("machine_home")) is not bool:
            raise ValueError("native guided elevation home encoders are unavailable")
        home = home and station["guides_open"] and station["machine_home"]
    return home


class ToteExchangeEvaluator:
    """Append-only, causal scorer; reusable for online and offline evaluation.

    A recovery can be scored by replaying the parent prefix and recovery suffix
    in chronological order.  A suffix without origin evidence cannot pass.
    """

    def __new__(cls, spec, **kwargs):
        if cls is ToteExchangeEvaluator and spec.get("goal", {}).get("targets"):
            from .tote_full_shelf import FullShelfToteExchangeEvaluator
            return object.__new__(FullShelfToteExchangeEvaluator)
        return object.__new__(cls)

    def __init__(self, spec: Mapping[str, Any], *, attempt_id: str = "attempt",
                 branch_epoch: int = 0):
        self.spec = copy.deepcopy(dict(spec))
        self.attempt_id, self.branch_epoch = attempt_id, int(branch_epoch)
        self.events: list[Any] = []
        self.errors: list[str] = []
        self.initial: dict[str, Any] | None = None
        self.previous: dict[str, Any] | None = None
        self.previous_time: float | None = None
        self.previous_tick: int | None = None
        self.seen_sample_ids: set[str] = set()
        self.carried: set[str] = set()
        self.dropped: set[str] = set()
        self.ever_dropped: set[str] = set()
        self.stable_since: dict[str, float] = {}
        self.receipts: dict[str, dict[str, Any]] = {}
        self.valid_scans: dict[str, dict[str, Any]] = {}
        self.confirmed_bin: str | None = None
        self.physical_since: float | None = None
        self.terminal_failures: set[str] = set()
        self.conditions = {name: False for name in (
            "correct_loaded_tote", "loaded_tote_delivered_products_conserved",
            "empty_tote_placed_stably", "exchange_registered",
        )}
        if self.spec.get("required_elevation_home"):
            self.conditions["elevation_station_home"] = False
        self.last_sample_id = ""

    def _event(self, kind: str, tick: int, *, entities: Iterable[str] = (),
               level: str = "recoverable_failure", payload: Mapping[str, Any] | None = None) -> None:
        self.events.append(make_event(
            attempt_id=self.attempt_id, branch_epoch=self.branch_epoch,
            kind=kind, start_tick=max(0, tick), level=level, stage="tote_exchange",
            entities=entities, detector_version=TASK_VERSION, source="world_fact_judgement",
            observability="privileged", payload=payload,
            evidence_refs=(f"observations.jsonl#{self.last_sample_id}/world_fact",),
        ))

    def observe(self, observation: Mapping[str, Any] | Any) -> dict[str, Any]:
        row = observation.to_dict() if hasattr(observation, "to_dict") else dict(observation)
        self.last_sample_id = str(row.get("sample_id", ""))
        try:
            self._observe(row)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            reason = f"{self.last_sample_id or '<missing sample_id>'}: {type(exc).__name__}: {exc}"
            self.errors.append(reason)
            self.conditions = dict.fromkeys(self.conditions, False)
            self._event("evidence_incomplete", self.previous_tick or 0,
                        level="infrastructure", entities=(self.last_sample_id,),
                        payload={"reason": reason})
        return self.result()

    def _observe(self, row: Mapping[str, Any]) -> None:
        if not self.last_sample_id or self.last_sample_id in self.seen_sample_ids:
            raise ValueError("missing or duplicate sample_id")
        self.seen_sample_ids.add(self.last_sample_id)
        if row.get("attempt_id") != self.attempt_id or row.get("branch_epoch") != self.branch_epoch:
            raise ValueError("observation crosses attempt or branch boundary")
        time = _number(row["sim_time"])
        tick = row["local_tick"]
        if not isinstance(tick, int) or isinstance(tick, bool) or tick < 0 or time < 0:
            raise ValueError("invalid tick or simulation time")
        thresholds = self.spec["thresholds"]
        for name, value in thresholds.items():
            if _number(value) <= 0:
                raise ValueError(f"invalid threshold: {name}")
        if self.previous_time is not None:
            if tick <= self.previous_tick or time <= self.previous_time:
                raise ValueError("observations must be strictly chronological")
            if time - self.previous_time > thresholds["max_sample_gap_seconds"] + 1e-9:
                raise ValueError("sampling gap cannot establish continuous containment or stability")
        if row.get("source_fidelity", "full") != "full":
            raise ValueError("full world-state evidence is required")
        if row.get("availability", {}).get("world_fact") is not True:
            raise ValueError("world_fact availability is missing")
        world = row["world_fact"]
        if self.spec.get("required_elevation_home"):
            self.conditions["elevation_station_home"] = _elevation_home(world,
                require_guides_open=self.spec.get("required_elevation_guides_open", False))
        if world["physics_valid"] is not True:
            raise ValueError("backend reported invalid physics")
        if not isinstance(world["robot_fallen"], bool):
            raise ValueError("robot_fallen must be measured")  # noqa: TRY004 -- invalid evidence uses the uniform ValueError contract
        state = world["tote_exchange"]
        if state["schema"] != "fede.eal.tote_exchange.world.v1":
            raise ValueError("unsupported tote world schema")
        bins, products = state["bins"], state["products"]
        goal = self.spec["goal"]
        old, slot, destination = goal["old_bin_id"], goal["slot_id"], goal["destination_id"]
        expected_products = set(goal["product_ids"])
        if set(products) != expected_products:
            raise ValueError("product identity inventory differs from the task inventory")
        if not {old, *goal["spare_bin_ids"]}.issubset(bins):
            raise ValueError("missing task tote identity")
        for name, tote in bins.items():
            _vec(tote["position"])
            _rotation(tote["quaternion_xyzw"])
            _vec(tote["linear_velocity"])
            _vec(tote["angular_velocity"])
            if not isinstance(tote["held_by"], list):
                raise ValueError(f"held_by must be a contact-derived list: {name}")  # noqa: TRY004 -- invalid evidence uses the uniform ValueError contract
            if tote["support_id"] is not None and not isinstance(tote["support_id"], str):
                raise ValueError("support_id must identify a measured support")
        contained: dict[str, set[str]] = {}
        for bin_id in [old, *goal["spare_bin_ids"]]:
            contained[bin_id] = {
                product_id for product_id, product in products.items()
                if _inside(product, bins[bin_id], self.spec["product_geometry"][product_id],
                           self.spec["bin_geometry"][bin_id], thresholds["containment_tolerance_m"])
            }
        for product_id, product in products.items():
            if not isinstance(product["damaged"], bool) or not isinstance(product["recoverable"], bool):
                raise ValueError("product damage and recovery evidence is missing")  # noqa: TRY004 -- invalid evidence uses the uniform ValueError contract
            if product["damaged"] or not product["recoverable"]:
                if product_id not in self.terminal_failures:
                    self._event("product_irrecoverable", tick, entities=(product_id,), level="terminal")
                self.terminal_failures.add(product_id)
        if world["robot_fallen"] and "robot_fall" not in self.terminal_failures:
            self.terminal_failures.add("robot_fall")
            self._event("robot_fall", tick, entities=("robot",), level="terminal")
        if self.initial is None:
            if state["terminal_receipts"]:
                raise ValueError("initial state contains stale terminal receipts")
            if not _placement(bins[old], self.spec["regions"][slot], slot, thresholds, slot=True):
                raise ValueError("designated loaded tote is not initially stable in the designated slot")
            if contained[old] != expected_products:
                raise ValueError("initial product inventory is not inside the designated loaded tote")
            for spare in goal["spare_bin_ids"]:
                if bins[spare]["support_id"] != goal["reserve_id"] or contained[spare]:
                    raise ValueError("replacement tote is not initially empty in the reserve stack")
            self.initial = copy.deepcopy(state)
        for bin_id, tote in bins.items():
            initial_tote = self.initial["bins"].get(bin_id)
            if initial_tote is None:
                raise ValueError("tote identity appeared after the initial sample")
            displacement = _norm(a - b for a, b in zip(tote["position"], initial_tote["position"]))
            if tote["held_by"] and tote["support_id"] is None and displacement >= thresholds["min_carry_distance_m"]:
                self.carried.add(bin_id)
        outside = expected_products - contained[old]
        for product_id in sorted(outside - self.dropped):
            self._event("drop", tick, entities=(product_id,), payload={"recoverable": True})
        for product_id in sorted(self.dropped - outside):
            self._event("product_recovered", tick, entities=(product_id,), level="info")
        self.dropped = outside
        self.ever_dropped.update(outside)
        placements = {old: _placement(bins[old], self.spec["regions"][destination], destination, thresholds, slot=False)
                           and not outside}
        placements.update({spare: _placement(bins[spare], self.spec["regions"][slot], slot, thresholds, slot=True)
                           and not contained[spare] for spare in goal["spare_bin_ids"]})
        for bin_id, placed in placements.items():
            if placed:
                self.stable_since.setdefault(bin_id, time)
            else:
                self.stable_since.pop(bin_id, None)
        stable = {name for name, since in self.stable_since.items()
                  if time - since + 1e-9 >= thresholds["settle_seconds"]}
        replacements = [name for name in goal["spare_bin_ids"] if name in stable and name in self.carried]
        self.conditions["correct_loaded_tote"] = old in self.carried and bins[old]["support_id"] != slot
        self.conditions["loaded_tote_delivered_products_conserved"] = old in stable and not outside and not self.terminal_failures
        self.conditions["empty_tote_placed_stably"] = len(replacements) == 1
        physical = all(self.conditions[name] for name in self.conditions
                       if name not in {"exchange_registered", "elevation_station_home"})
        if not physical:
            self.physical_since, self.confirmed_bin = None, None
        elif self.physical_since is None:
            self.physical_since = time
        self._read_receipts(state["terminal_receipts"], time, tick, replacements, physical)
        self.conditions["exchange_registered"] = bool(physical and self.confirmed_bin in replacements)
        previous_success = self.previous is not None and self.previous.get("task_success", False)
        success = all(self.conditions.values()) and not self.errors and not self.terminal_failures
        if success and not previous_success:
            self._event("task_success", tick, entities=(old, replacements[0], slot), level="info")
        self.previous = {"task_success": success}
        self.previous_time, self.previous_tick = time, tick

    def _read_receipts(self, rows: Any, time: float, tick: int,
                       replacements: list[str], physical: bool) -> None:
        if not isinstance(rows, list):
            raise ValueError("terminal_receipts must be an append-only list")  # noqa: TRY004 -- invalid evidence uses the uniform ValueError contract
        goal = self.spec["goal"]
        current: set[str] = set()
        for receipt in rows:
            rid = receipt["receipt_id"]
            if not isinstance(rid, str) or not rid or rid in current:
                raise ValueError("missing or duplicated terminal receipt identity")
            current.add(rid)
            if rid in self.receipts:
                if receipt != self.receipts[rid]:
                    raise ValueError("terminal receipt was mutated")
                continue
            receipt_time = _number(receipt["sim_time"])
            if receipt_time > time + 1e-9 or (self.previous_time is not None and receipt_time < self.previous_time - 1e-9):
                raise ValueError("terminal receipt timestamp is outside its observation interval")
            self.receipts[rid] = copy.deepcopy(receipt)
            identity_ok = (
                receipt.get("terminal_id") == goal["terminal_id"]
                and receipt.get("slot_id") == goal["slot_id"]
                and receipt.get("old_bin_id") == goal["old_bin_id"]
                and receipt.get("new_bin_id") in goal["spare_bin_ids"]
                and isinstance(receipt.get("transaction_id"), str) and bool(receipt["transaction_id"])
                and isinstance(receipt.get("evidence_ref"), str) and bool(receipt["evidence_ref"])
                and receipt.get("accepted") is True
            )
            if receipt.get("type") == "scan" and receipt.get("source") == "scanner" and identity_ok:
                self.valid_scans[rid] = copy.deepcopy(receipt)
                self._event("exchange_scan", tick, entities=(rid,), level="info")
                continue
            scan = self.valid_scans.get(receipt.get("scan_receipt_id", ""))
            confirm_ok = (
                receipt.get("type") == "confirm" and receipt.get("source") == "terminal"
                and identity_ok and scan is not None and physical
                and receipt.get("new_bin_id") in replacements
                and receipt_time >= self.physical_since
                and receipt_time >= scan["sim_time"]
                and all(receipt.get(key) == scan.get(key) for key in (
                    "transaction_id", "terminal_id", "slot_id", "old_bin_id", "new_bin_id"))
            )
            if confirm_ok:
                self.confirmed_bin = receipt["new_bin_id"]
                self._event("exchange_confirmed", tick, entities=(rid,), level="info")
            else:
                self._event("scan_rejected" if receipt.get("type") == "scan" else "wrong_sequence",
                            tick, entities=(rid,), payload={"recoverable": True, "reason": "invalid_identity_or_order"})
        if set(self.receipts) != current:
            raise ValueError("terminal receipt history was removed")

    def result(self) -> dict[str, Any]:
        success = all(self.conditions.values()) and not self.errors and not self.terminal_failures
        had_recoverable_event = any(event.level == "recoverable_failure" for event in self.events)
        status = "success" if success else "incomplete"
        if self.terminal_failures:
            status = "failed"
        if self.errors:
            status = "infrastructure_incomplete"
        return {
            "schema": "fede.eal.task_judgement.v1",
            "task_id": "tote_exchange", "task_version": TASK_VERSION,
            "variant": self.spec.get("variant"), "spec_sha256": sha256(self.spec),
            "attempt_id": self.attempt_id, "branch_epoch": self.branch_epoch,
            "status": status, "task_success": success,
            "conditions": dict(self.conditions),
            "clean_success": success and not had_recoverable_event,
            "recovered_success": success and had_recoverable_event,
            "recoverable": status == "incomplete",
            "termination_recommended": status in {"success", "failed", "infrastructure_incomplete"},
            "spilled_product_ids": sorted(self.ever_dropped),
            "unrecovered_product_ids": sorted(self.dropped),
            "terminal_failures": sorted(self.terminal_failures),
            "evidence_errors": list(self.errors),
            "events": [event.to_dict() for event in self.events],
            "basis": "world_fact", "privileged_failure_detection": True,
            "validation_scope": "world_fact_judgement_only",
            "native_execution_verified": False,
        }


def evaluate_tote_exchange(samples: Iterable[Mapping[str, Any]], spec: Mapping[str, Any],
                           *, attempt_id: str = "attempt", branch_epoch: int = 0) -> dict[str, Any]:
    evaluator = ToteExchangeEvaluator(spec, attempt_id=attempt_id, branch_epoch=branch_epoch)
    for row in samples:
        evaluator.observe(row)
    if evaluator.initial is None and not evaluator.errors:
        evaluator.errors.append("no initial world-state evidence")
    return evaluator.result()
