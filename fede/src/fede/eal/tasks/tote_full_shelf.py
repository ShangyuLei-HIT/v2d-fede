"""Causal multi-slot grader with a common physical final boundary."""
from __future__ import annotations

import copy

from ..schema import sha256
from .tote_exchange import ToteExchangeEvaluator, _elevation_home


class FullShelfToteExchangeEvaluator(ToteExchangeEvaluator):
    """Project the same append-only native stream into each frozen slot goal.

    Individual completion is never latched: all placements and confirmations
    must still hold in the latest sample, after every preceding exchange.
    """

    def __init__(self, spec, *, attempt_id="attempt", branch_epoch=0):
        self.spec = copy.deepcopy(dict(spec))
        self.attempt_id, self.branch_epoch = attempt_id, int(branch_epoch)
        self.errors = []
        self.initial = None
        self.last_sample_id = ""
        self.receipt_history = {}
        self.final_state_id = sha256({"sample_id": "", "world_fact": None})
        self.elevation_home = not spec.get("required_elevation_home", False)
        self.scorers = {}
        from ..scenes.tote_floor_reach import validate_floor_projection
        self.floor_projection = validate_floor_projection(self.spec)
        self.collateral_failures = set()
        targets = spec["goal"]["targets"]
        slots, old, spares, owned = [], [], [], []
        for target in targets:
            slots.append(target["slot_id"])
            old.append(target["old_bin_id"])
            spares.extend(target["spare_bin_ids"])
            owned.extend(target["product_ids"])
            sub = copy.deepcopy(dict(spec))
            sub["goal"] = copy.deepcopy(target)
            sub["required_elevation_home"] = False
            self.scorers[target["slot_id"]] = ToteExchangeEvaluator(
                sub, attempt_id=attempt_id, branch_epoch=branch_epoch)
        if (not targets or len(set(slots)) != len(slots) or len(set(old)) != len(old)
                or len(set(spares)) != len(spares) or set(old) & set(spares)
                or len(set(owned)) != len(owned) or set(owned) != set(spec["goal"]["product_ids"])):
            raise ValueError("full-shelf identities and ownership must form distinct frozen partitions")

    def observe(self, observation):
        row = observation.to_dict() if hasattr(observation, "to_dict") else dict(observation)
        self.last_sample_id = str(row.get("sample_id", ""))
        try:
            state = row["world_fact"]["tote_exchange"]
            self.final_state_id = sha256({"sample_id": self.last_sample_id, "world_fact": row["world_fact"]})
            if self.spec.get("required_elevation_home"):
                self.elevation_home = _elevation_home(row["world_fact"],
                    require_guides_open=self.spec.get("required_elevation_guides_open", False))
            expected_inventory = (self.floor_projection["inventory_product_ids"] if self.floor_projection
                                  else self.spec["goal"]["product_ids"])
            if set(state["products"]) != set(expected_inventory):
                raise ValueError("global product inventory differs from frozen full-shelf inventory")
            if self.floor_projection:
                if set(state["bins"]) != set(self.floor_projection["inventory_bin_ids"]):
                    raise ValueError("full bin inventory changed in frozen floor subset task")
                if set(row["world_fact"].get("inventory_products", {})) != set(self.floor_projection["inventory_background_product_ids"]):
                    raise ValueError("background product channel changed in frozen floor subset task")
                for identity, product in state["products"].items():
                    if product["damaged"] is not False or product["recoverable"] is not True:
                        self.collateral_failures.add("full_inventory_product_integrity:" + identity)
            current = {}
            registrations = {}
            for receipt in state["terminal_receipts"]:
                identity = receipt["receipt_id"]
                if identity in current or (identity in self.receipt_history
                                           and self.receipt_history[identity] != receipt):
                    raise ValueError("global terminal history was duplicated or mutated")
                current[identity] = receipt
                if receipt.get("type") == "confirm" and receipt.get("accepted") is True:
                    transaction = receipt.get("transaction_id")
                    exchange = (receipt.get("slot_id"), receipt.get("old_bin_id"), receipt.get("new_bin_id"))
                    if transaction in registrations and registrations[transaction] != exchange:
                        raise ValueError("one terminal transaction was reused across physical exchanges")
                    registrations[transaction] = exchange
            if not self.receipt_history.keys() <= current.keys():
                raise ValueError("global terminal history was removed")
            self.receipt_history = copy.deepcopy(current)
            for target in self.spec["goal"]["targets"]:
                projected = copy.deepcopy(row)
                projected_state = projected["world_fact"]["tote_exchange"]
                projected_state["products"] = {p: state["products"][p] for p in target["product_ids"]}
                projected_state["terminal_receipts"] = [r for r in state["terminal_receipts"]
                    if r.get("slot_id") == target["slot_id"]]
                self.scorers[target["slot_id"]].observe(projected)
            if self.initial is None:
                self.initial = copy.deepcopy(state)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            self.errors.append(f"{self.last_sample_id}: {type(exc).__name__}: {exc}")
        return self.result()

    def result(self):
        target_results = {key: scorer.result() for key, scorer in self.scorers.items()}
        errors = self.errors + [f"{key}: {e}" for key, r in target_results.items()
                               for e in r["evidence_errors"]]
        failures = sorted({e for r in target_results.values() for e in r["terminal_failures"]} | self.collateral_failures)
        success = (bool(target_results) and all(r["task_success"] for r in target_results.values())
                   and self.elevation_home and not errors and not failures)
        status = "infrastructure_incomplete" if errors else ("failed" if failures else ("success" if success else "incomplete"))
        conditions = {key: r["task_success"] for key, r in target_results.items()}
        events = {event["event_id"]: event for r in target_results.values() for event in r["events"]}
        return {"schema": "fede.eal.task_judgement.v1", "task_id": "tote_exchange",
            "task_version": self.spec["task_version"], "variant": self.spec.get("variant"),
            "spec_sha256": sha256(self.spec), "attempt_id": self.attempt_id,
            "branch_epoch": self.branch_epoch, "status": status, "task_success": success,
            "conditions": conditions, "target_results": target_results,
            "completed_target_count": sum(conditions.values()), "target_count": len(conditions),
            "final_state_id": self.final_state_id, "final_sample_id": self.last_sample_id,
            "all_targets_at_common_final_boundary": success,
            "elevation_station_home": self.elevation_home,
            "clean_success": success and all(r["clean_success"] for r in target_results.values()),
            "recovered_success": success and any(r["recovered_success"] for r in target_results.values()),
            "recoverable": status == "incomplete",
            "termination_recommended": status in {"success", "failed", "infrastructure_incomplete"},
            "spilled_product_ids": sorted({p for r in target_results.values() for p in r["spilled_product_ids"]}),
            "unrecovered_product_ids": sorted({p for r in target_results.values() for p in r["unrecovered_product_ids"]}),
            "terminal_failures": failures, "evidence_errors": errors,
            "events": list(events.values()),
            "basis": "world_fact", "privileged_failure_detection": True,
            "validation_scope": "world_fact_judgement_only", "native_execution_verified": False,
            **({"evaluation_scope":self.floor_projection["evaluation_scope"],
                "requested_target_count":len(self.floor_projection["requested_goal"]["targets"]),
                "selected_target_count":len(conditions),"skipped_targets":copy.deepcopy(self.floor_projection["skipped_targets"]),
                "historical_entire_shelf_task_success_claimed":False} if self.floor_projection else {})}
