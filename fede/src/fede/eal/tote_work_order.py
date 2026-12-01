"""Physical exchange ordering shared by the two engineering references.

This plans from authored support geometry. It neither resets an episode nor
establishes that a tote was picked, placed, scanned or registered.
"""
from __future__ import annotations

import copy
import math


def ordered_exchange_targets(public):
    """Fill rear dispatch cells first and unstack each reserve from the top.

    Reject conflicting assignments rather than proceeding through a lower
    replacement whose upper neighbour remains, or blocking a later rear cell.
    Returned jobs are detached from the frozen public work order.
    """
    goal = public["goal"]
    targets = copy.deepcopy(goal.get("targets") or [goal])
    nominal = {t["id"]: t for t in public["workcell"]["nominal_totes"]}
    regions = public["workcell"].get("regions", {})
    if not goal.get("targets") and len(targets[0]["spare_bin_ids"]) > 1:
        # The legacy single-slot task permits any one of three stacked
        # spares. Choose an allowed top tote without editing the native goal.
        selected = max(targets[0]["spare_bin_ids"],
            key=lambda identity: (float(nominal[identity]["position_xyz"][2]), identity))
        targets[0]["spare_bin_ids"] = [selected]
    reserves = {}
    for target in targets:
        if len(target["spare_bin_ids"]) != 1:
            raise ValueError("engineering ordering requires one assigned replacement per exchange")
        reserves.setdefault(target["reserve_id"], []).append(target)
    destination_order = {}
    for reserve, group in reserves.items():
        destinations = [regions.get(t["destination_id"], {}) for t in group]
        supports = {r.get("support_prim_path") for r in destinations}
        if len(supports) == 1 and None not in supports and all("center_xyz" in r for r in destinations):
            depth = min(_depth(r) for r in destinations)
            destination_order[reserve] = (next(iter(supports)), -depth, reserve)
        else:
            destination_order[reserve] = ("", 0., reserve)
    ordered = sorted(targets, key=lambda t: (destination_order[t["reserve_id"]],
        -float(nominal[t["spare_bin_ids"][0]]["position_xyz"][2]), t["slot_id"]))
    # Validate both physical constraints. Future assignments can interleave
    # stacks and table rows such that a simple sort cannot satisfy both.
    for index, earlier in enumerate(ordered):
        for later in ordered[index + 1:]:
            if (earlier["reserve_id"] == later["reserve_id"]
                    and nominal[earlier["spare_bin_ids"][0]]["position_xyz"][2]
                    < nominal[later["spare_bin_ids"][0]]["position_xyz"][2] - 1e-6):
                raise ValueError("exchange assignment conflicts with top-first physical unstacking")
            a, b = regions.get(earlier["destination_id"], {}), regions.get(later["destination_id"], {})
            if (a.get("support_prim_path") is not None
                    and a.get("support_prim_path") == b.get("support_prim_path")
                    and _depth(a) < _depth(b) - 1e-6):
                raise ValueError("exchange assignment conflicts with rear-first dispatch access")
    return ordered


def _depth(region):
    yaw = float(region.get("support_yaw_rad", region.get("yaw_rad", 0.)))
    x, y = map(float, region["center_xyz"][:2])
    if not all(map(math.isfinite, (x, y, yaw))):
        raise ValueError("dispatch support geometry must be finite")
    return -math.sin(yaw) * x + math.cos(yaw) * y
