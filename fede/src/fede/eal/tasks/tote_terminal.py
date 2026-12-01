"""Causal barcode scanner and exchange terminal for the tote task.

This is a geometric scanner model, not image barcode decoding. The native
backend supplies camera/label transforms and first-hit PhysX rays; acceptance
is computed here from projection, facing, range and occlusion. It never takes
an ``accepted`` or ``success`` flag from a controller. Persist ``evidence`` and
``receipts`` in the EaL bundle and expose only actual tool results to policy.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .tote_exchange import _norm, _number, _rotation, _vec


class ToteTerminal:
    """State belongs to one episode and is restored only by prefix replay."""

    def __init__(self, spec: Mapping[str, Any], *, max_read_age_seconds: float = 60.0):
        self.spec = copy.deepcopy(dict(spec))
        self.max_read_age_seconds = _number(max_read_age_seconds)
        if self.max_read_age_seconds <= 0:
            raise ValueError("max_read_age_seconds must be positive")
        self.receipts: list[dict[str, Any]] = []
        self.evidence: list[dict[str, Any]] = []
        self._reads: dict[tuple[str, str], dict[str, Any]] = {}
        self._scans: dict[str, dict[str, Any]] = {}
        self._registrations: dict[str, dict[str, Any]] = {}
        self._last_time = -1.0

    def _time(self, sim_time: float) -> float:
        value = _number(sim_time)
        if value < 0 or value < self._last_time:
            raise ValueError("terminal clock moved backwards")
        self._last_time = value
        return value

    @staticmethod
    def _identifier(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
        return value

    def _goal_for(self, new_bin_id: str, slot_id: str | None = None):
        goal = self.spec["goal"]
        targets = goal.get("targets")
        if not targets:
            return goal
        matches = [t for t in targets if new_bin_id in t["spare_bin_ids"]
                   and (slot_id is None or slot_id == t["slot_id"])]
        if len(matches) != 1:
            raise ValueError("replacement and slot must identify one frozen exchange")
        return matches[0]

    def read_label(self, *, transaction_id: str, entity_id: str,
                   camera: Mapping[str, Any], label: Mapping[str, Any],
                   first_hits: Sequence[Mapping[str, Any]], sim_time: float,
                   observation_ref: str) -> dict[str, Any]:
        """Read one label using five native rays: center then four corners.

        Camera uses optical +Z forward, +X right, +Y down. ``label`` provides
        native ``corners_world`` in perimeter order, ``normal_world``, and a
        ``surface_prim_path`` (the collidable label or backing surface). Ray
        first-hit paths must match that surface or its descendants; their
        measured distances must agree with the native label pose.
        """
        time = self._time(sim_time)
        self._identifier(transaction_id, "transaction_id")
        self._identifier(observation_ref, "observation_ref")
        goal = self.spec["goal"]
        valid_entities = {goal["slot_id"], goal["old_bin_id"], *goal["spare_bin_ids"]}
        for target in goal.get("targets", []):
            valid_entities.update((target["slot_id"], target["old_bin_id"], *target["spare_bin_ids"]))
        reasons = []
        if entity_id not in valid_entities or label.get("entity_id") != entity_id:
            reasons.append("identity_mismatch")
        position = _vec(camera["position"])
        rotation = _rotation(camera["quaternion_xyzw"])
        if len(label["corners_world"]) != 4:
            raise ValueError("four label corners are required")
        corners = [_vec(corner) for corner in label["corners_world"]]
        center = tuple(sum(c[i] for c in corners) / 4 for i in range(3))
        normal = _vec(label["normal_world"])
        normal_norm = _norm(normal)
        if not 0.99 <= normal_norm <= 1.01:
            raise ValueError("label normal must be normalized")
        surface = self._identifier(label["surface_prim_path"], "surface_prim_path")
        if not surface.startswith("/"):
            raise ValueError("surface_prim_path must be an absolute USD prim path")
        width, height = _number(camera["width"]), _number(camera["height"])
        fx, fy, cx, cy = (_number(camera[key]) for key in ("fx", "fy", "cx", "cy"))
        if min(width, height, fx, fy) <= 0:
            raise ValueError("camera intrinsics must be positive")
        min_range = _number(camera.get("min_range_m", 0.1))
        max_range = _number(camera.get("max_range_m", 2.0))
        if not 0 < min_range < max_range:
            raise ValueError("invalid scanner range")
        delta = [center[i] - position[i] for i in range(3)]
        distance = _norm(delta)
        if not min_range <= distance <= max_range:
            reasons.append("outside_range")
        facing = sum(normal[i] * -delta[i] for i in range(3)) / max(distance * normal_norm, 1e-12)
        if facing < math.cos(math.radians(60)):
            reasons.append("label_facing_away")
        pixels = []
        for corner in corners:
            relative = [corner[i] - position[i] for i in range(3)]
            local = [sum(rotation[j][i] * relative[j] for j in range(3)) for i in range(3)]
            if local[2] <= 0:
                reasons.append("behind_camera")
                continue
            pixels.append((fx * local[0] / local[2] + cx, fy * local[1] / local[2] + cy))
        if len(pixels) == 4:
            if any(not (3 <= x <= width - 3 and 3 <= y <= height - 3) for x, y in pixels):
                reasons.append("outside_camera")
            if min(math.dist(pixels[i], pixels[(i + 1) % 4]) for i in range(4)) < 12:
                reasons.append("insufficient_pixel_size")
        if len(first_hits) != 5:
            raise ValueError("center plus four corner native first-hit ray results are required")
        for point, hit in zip([center, *corners], first_hits):
            path = hit.get("prim_path")
            if not isinstance(path, str) or not (path == surface or path.startswith(surface + "/")):
                reasons.append("occluded")
                continue
            expected = math.dist(point, position)
            if abs(_number(hit["distance_m"]) - expected) > 0.01:
                reasons.append("ray_distance_mismatch")
        evidence_id = f"barcode_read_{len(self.evidence):06d}"
        result = {
            "schema": "fede.eal.barcode_read.v1", "evidence_id": evidence_id,
            "transaction_id": transaction_id, "entity_id": entity_id, "sim_time": time,
            "observation_ref": observation_ref, "accepted": not reasons,
            "reasons": sorted(set(reasons)), "scanner_model": "native_geometry_and_first_hit_rays",
            "image_decoding_verified": False,
            "measurement": {"camera": copy.deepcopy(dict(camera)), "label": copy.deepcopy(dict(label)),
                            "first_hits": copy.deepcopy(list(first_hits)), "pixels": pixels,
                            "range_m": distance, "facing_cosine": facing},
        }
        self.evidence.append(result)
        # A failed rescan invalidates an old read for this transaction/entity.
        self._reads.pop((transaction_id, entity_id), None)
        if result["accepted"]:
            self._reads[(transaction_id, entity_id)] = copy.deepcopy(result)
        return {key: copy.deepcopy(result[key]) for key in (
            "evidence_id", "entity_id", "sim_time", "accepted", "reasons", "scanner_model")}

    def _receipt(self, *, kind: str, transaction_id: str, new_bin_id: str, sim_time: float,
                 accepted: bool, reasons: list[str], slot_id: str | None = None,
                 **extra: Any) -> dict[str, Any]:
        rid = f"{kind}_{len(self.receipts):06d}"
        goal = self._goal_for(new_bin_id, slot_id)
        receipt = {
            "receipt_id": rid, "type": kind,
            "source": "scanner" if kind == "scan" else "terminal",
            "terminal_id": goal["terminal_id"], "slot_id": goal["slot_id"],
            "old_bin_id": goal["old_bin_id"], "new_bin_id": new_bin_id,
            "transaction_id": transaction_id, "sim_time": sim_time,
            "accepted": accepted, "reasons": reasons,
            "evidence_ref": "terminal.jsonl#" + rid, **extra,
        }
        self.receipts.append(copy.deepcopy(receipt))
        return receipt

    def scan_exchange(self, *, transaction_id: str, new_bin_id: str,
                      sim_time: float, slot_id: str | None = None) -> dict[str, Any]:
        """Issue a scan receipt only after this transaction has read all IDs."""
        time = self._time(sim_time)
        self._identifier(transaction_id, "transaction_id")
        goal = self._goal_for(new_bin_id, slot_id)
        reasons, refs = [], []
        if new_bin_id not in goal["spare_bin_ids"]:
            reasons.append("wrong_replacement_identity")
        for entity in (goal["slot_id"], goal["old_bin_id"], new_bin_id):
            read = self._reads.get((transaction_id, entity))
            if read is None:
                reasons.append(f"label_not_read:{entity}")
            elif time - read["sim_time"] > self.max_read_age_seconds:
                reasons.append(f"label_read_expired:{entity}")
            else:
                refs.append("terminal_reads.jsonl#" + read["evidence_id"])
        receipt = self._receipt(kind="scan", transaction_id=transaction_id, new_bin_id=new_bin_id,
                                sim_time=time, accepted=not reasons, reasons=reasons,
                                slot_id=slot_id,
                                read_evidence_refs=refs,
                                scanner_model="native_geometry_and_first_hit_rays")
        if receipt["accepted"]:
            self._scans[receipt["receipt_id"]] = copy.deepcopy(receipt)
        return receipt

    def confirm(self, *, transaction_id: str, new_bin_id: str,
                scan_receipt_id: str, sim_time: float,
                slot_id: str | None = None) -> dict[str, Any]:
        """Register a scanned exchange; physical completion is scored separately.

        A premature registration is still a real terminal action, but the EaL
        evaluator rejects it and requires a new confirmation after placement.
        """
        time = self._time(sim_time)
        self._identifier(transaction_id, "transaction_id")
        scan = self._scans.get(scan_receipt_id)
        goal = self._goal_for(new_bin_id, slot_id)
        reasons = []
        if scan is None:
            reasons.append("no_accepted_scan")
        elif (scan["transaction_id"] != transaction_id or scan["new_bin_id"] != new_bin_id
              or scan["slot_id"] != goal["slot_id"] or scan["old_bin_id"] != goal["old_bin_id"]):
            reasons.append("scan_identity_mismatch")
        elif time - scan["sim_time"] > self.max_read_age_seconds:
            reasons.append("scan_expired")
        existing = self._registrations.get(transaction_id)
        if existing is not None and (existing["new_bin_id"] != new_bin_id
                                     or existing["slot_id"] != goal["slot_id"]):
            reasons.append("registered_transaction_identity_conflict")
        registration_id = existing["registration_id"] if existing else f"exchange_{len(self._registrations):06d}"
        receipt = self._receipt(kind="confirm", transaction_id=transaction_id, new_bin_id=new_bin_id,
                                sim_time=time, accepted=not reasons, reasons=reasons,
                                slot_id=slot_id,
                                scan_receipt_id=scan_receipt_id,
                                registration_id=registration_id if not reasons else None,
                                idempotent=existing is not None and not reasons)
        if not reasons and existing is None:
            self._registrations[transaction_id] = copy.deepcopy(receipt)
        return receipt

    def registration_snapshot(self) -> list[dict[str, Any]]:
        """One immutable system registration per accepted transaction."""
        return copy.deepcopy(list(self._registrations.values()))

    def receipt_snapshot(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self.receipts)
