"""Deterministic fake worker used for M0 contract and recovery tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contracts import Attempt, AttemptKind, Failure, FailureType, Status, Verdict, VerdictRecord
from .ids import state_digest


@dataclass
class FakeWorld:
    seed: int = 0
    tick: int = 0
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    held: bool = False
    goal: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    failure_mode: str | None = None
    failure_at: int | None = None
    drop_distance: float = 0.0

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)
        self.goal = np.asarray(self.goal, dtype=np.float64)

    def inject_failure(self, mode: str, *, at_tick: int | None = None):
        self.failure_mode = str(mode)
        self.failure_at = self.tick if at_tick is None else int(at_tick)

    def attach(self):
        self.held = True

    def detach(self):
        self.held = False

    def step(self, action=None):
        if isinstance(action, dict):
            action = action.get("velocity", action.get("drive_pos", np.zeros(3)))
        action = (
            np.zeros(3) if action is None else np.asarray(action, dtype=np.float64).reshape(-1)[:3]
        )
        if action.size < 3:
            action = np.pad(action, (0, 3 - action.size))
        self.velocity = action.copy()
        self.position += self.velocity
        self.tick += 1
        if self.failure_mode and self.failure_at is not None and self.tick >= self.failure_at:
            if self.failure_mode in {"no_grasp", "slip", "drop", "wrong_object"}:
                self.held = False
            if self.failure_mode in {"drop", "off_table", "translation", "rotation"}:
                self.drop_distance = max(self.drop_distance, 0.1)
            if self.failure_mode in {"drop", "off_table"}:
                self.position[2] = -0.1
            if self.failure_mode == "translation":
                self.position[0] += 0.02
        return self.fact()

    def fact(self):
        return {
            "tick": self.tick,
            "actors": [
                {
                    "name": "object",
                    "category": "box",
                    "pose": tuple(self.position) + (1.0, 0.0, 0.0, 0.0),
                    "velocity": tuple(self.velocity),
                }
            ],
            "joint_qpos": tuple(self.position),
            "joint_qvel": tuple(self.velocity),
            "attached": {"object": self.held},
            "drop_distance": self.drop_distance,
        }

    facts = fact

    def digest(self):
        return state_digest(
            self.position,
            self.velocity,
            np.asarray([self.tick], dtype=np.float64),
            names=("object",),
        )

    def snapshot(self):
        return {
            "tick": self.tick,
            "seed": self.seed,
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist(),
            "held": self.held,
            "goal": self.goal.tolist(),
            "failure_mode": self.failure_mode,
            "failure_at": self.failure_at,
            "drop_distance": self.drop_distance,
        }

    @classmethod
    def restore(cls, s):
        return cls(
            seed=int(s.get("seed", 0)),
            tick=int(s["tick"]),
            position=np.asarray(s["position"]),
            velocity=np.asarray(s["velocity"]),
            held=bool(s.get("held", False)),
            goal=np.asarray(s.get("goal", [1.0, 0.0, 0.0])),
            failure_mode=s.get("failure_mode"),
            failure_at=s.get("failure_at"),
            drop_distance=float(s.get("drop_distance", 0.0)),
        )

    def replay(self, actions, until_tick=None):
        if isinstance(actions, dict) and "tick" in actions:
            actions = [
                {"drive_pos": np.asarray(actions.get("drive_pos", ()))[i]}
                for i in range(len(actions["tick"]))
            ]
        for action in actions:
            if until_tick is not None and self.tick >= until_tick:
                break
            self.step(action)
        return self.digest()

    def settle(self, max_ticks: int = 125):
        """Advance a hold segment until velocity is negligible."""
        for _ in range(max(0, int(max_ticks))):
            if float(np.linalg.norm(self.velocity)) < 1e-6:
                break
            self.step(np.zeros(3))
        return self.digest()

    def checkpoint(self):
        return {"tick": self.tick, "state_digest": self.digest(), "snapshot": self.snapshot()}


class FakeWorker:
    def __init__(self, seed=0):
        self.world = FakeWorld(seed=seed)
        self.episode = None

    def hello(self):
        return {
            "worker": "fake",
            "protocol": "fede-wire-1",
            "capabilities": {"recovery_endpoint": "attempt.recover"},
            "tasks": ["fake"],
            "embodiments": ["fake"],
        }

    def start_episode(self, spec):
        self.episode = dict(spec)
        self.world = FakeWorld(seed=int(spec.get("seed", 0)))
        return {
            "setup_digest": self.world.digest(),
            "unstable": False,
            "actor_registry": [{"name": "object", "category": "box"}],
        }

    def close(self):
        self.episode = None

    def run_attempt(self, request=None, **kwargs):
        request = dict(request or {}, **kwargs)
        AttemptKind.parse(request.get("attempt_kind", "initial"))
        actions = request.get("actions", ())
        if actions:
            self.world.replay(actions, until_tick=request.get("until_tick"))
        fail = request.get("failure") or request.get("force_failure")
        success = not bool(fail)
        if fail is True:
            fail = "premature_finish"
        if fail:
            aliases = {"drop": "object_drop", "slip": "grasp_slip", "no_grasp": "grasp_miss", "off_table": "object_off_table"}
            ftype = FailureType.parse(aliases.get(fail, fail) if isinstance(fail, str) else "unknown")
            failure = Failure(
                type=ftype,
                recoverable=ftype
                in {FailureType.GRASP_MISS, FailureType.PLAN_FAILURE, FailureType.PREMATURE_FINISH},
                first_detected_tick=self.world.tick,
            )
        else:
            failure = None
        verdict = VerdictRecord(
            rt_native=Verdict.SUCCESS if success else Verdict.FAIL,
            hb_strict=Verdict.SUCCESS if success else Verdict.FAIL,
            first_success_tick=self.world.tick if success else None,
        )
        return {
            "status": "valid",
            "verdict": verdict.to_dict(),
            "failure": failure.to_dict() if failure else None,
            "ticks": self.world.tick,
            "state_digest": self.world.digest(),
            "checkpoint": self.world.checkpoint() if fail else None,
        }

    def replay(self, actions, until_tick=None):
        if isinstance(actions, dict) and "snapshot" in actions:
            self.world = FakeWorld.restore(actions["snapshot"])
            return {"state_digest": self.world.digest(), "digest_match": self.world.digest() == actions.get("state_digest")}
        return {"state_digest": self.world.replay(actions, until_tick)}

    def recover(self, request=None, **kwargs):
        """Exercise the same prefix-then-child protocol as the native worker.

        The fake worker is deliberately explicit about a missing checkpoint
        digest so protocol tests cannot turn an unverified restore into a
        passing recovery gate.
        """
        request = dict(request or {}, **kwargs)
        checkpoint = dict(request.get("checkpoint") or {})
        snapshot = checkpoint.get("snapshot")
        if not isinstance(snapshot, dict):
            return {"status": "infra_error", "reason": "checkpoint snapshot is required"}
        # The checkpoint's recorded state is evidence, not an expected value
        # for a fresh restore.  Callers must pass it explicitly when they want
        # a digest gate; otherwise the result remains unverified.
        expected = request.get("expected_checkpoint_digest")
        restored = self.replay({"snapshot": snapshot, "state_digest": expected})
        actual = restored.get("state_digest")
        digest_match = None if expected is None else actual == str(expected)
        digest_status = "unavailable" if expected is None else "match" if digest_match else "mismatch"
        checkpoint_receipt = {
            "kind": request.get("checkpoint_kind", "failure_settled"),
            "tick": int(self.world.tick),
            "state_digest": actual,
            "expected_state_digest": expected,
            "digest_match": digest_match,
            "digest_status": digest_status,
        }
        if digest_match is False:
            return {
                "schema": "fede.native.recovery.v1",
                "status": "restore_failed",
                "checkpoint": checkpoint_receipt,
                "reason": "checkpoint_digest_mismatch",
            }
        child = self.run_attempt(
            {
                **request,
                "attempt_kind": "recovery",
                "actions": request.get("recovery_actions", ()),
                "failure": None,
            }
        )
        return {
            "schema": "fede.native.recovery.v1",
            "status": child.get("status", "infra_error"),
            "attempt_kind": "recovery",
            "parent_attempt_id": request.get("parent_attempt_id"),
            "checkpoint": checkpoint_receipt,
            "recovery": child,
        }


def four_outcome_fixture() -> dict[str, Attempt]:
    """Return one valid synthetic attempt for each closed outcome label."""

    def attempt(aid, kind, success):
        verdict = Verdict.SUCCESS if success else Verdict.FAIL
        return Attempt(
            attempt_id=aid,
            episode_id="ep_fixture",
            attempt_kind=kind,
            status=Status.VALID,
            verdict=VerdictRecord(rt_native=verdict, hb_strict=verdict),
        )

    return {
        "first_success": attempt("at_first", AttemptKind.INITIAL, True),
        "complete_fail": attempt("at_fail", AttemptKind.INITIAL, False),
        "episode_recovery_success": attempt("at_recovery", AttemptKind.RECOVERY, True),
        "correction_still_fail": attempt("at_correction", AttemptKind.RECOVERY, False),
    }
