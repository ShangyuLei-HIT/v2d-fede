"""Optional inclusive wall timers; no simulation or evidence values are changed."""
from __future__ import annotations

import time
from functools import wraps

_ACTIVE = None


def current_wall_profile():
    return _ACTIVE


class NativeWallProfile:
    def __init__(self, *, fine_contacts=False):
        self.started = time.perf_counter_ns()
        self.fine_contacts = bool(fine_contacts)
        self.rows, self.restores, self.skipped = {}, [], []
        self.previous = None

    def call(self, name, function, *args, **kwargs):
        started = time.perf_counter_ns()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter_ns() - started
            row = self.rows.setdefault(name, {"calls": 0, "wall_ns": 0, "min_ns": elapsed, "max_ns": elapsed})
            row["calls"] += 1
            row["wall_ns"] += elapsed
            row["min_ns"], row["max_ns"] = min(row["min_ns"], elapsed), max(row["max_ns"], elapsed)

    def wrap(self, owner, attribute, name):
        original = getattr(owner, attribute, None)
        if not callable(original):
            self.skipped.append(name)
            return
        owned = attribute in getattr(owner, "__dict__", {})
        @wraps(original)
        def measured(*args, **kwargs):
            return self.call(name, original, *args, **kwargs)
        try:
            setattr(owner, attribute, measured)
        except (AttributeError, TypeError):
            self.skipped.append(name)
            return
        self.restores.append((owner, attribute, original, owned))

    def summary(self):
        return {"schema": "fede.eal.native_diagnostic_timing.v1",
            "scope": "inclusive_wall_timing_only; no qualification or budget calibration",
            "nested_regions": True, "fine_contacts": self.fine_contacts,
            "wall_seconds_since_install": (time.perf_counter_ns()-self.started)/1e9,
            "regions": {name: {"calls": row["calls"], "wall_seconds": row["wall_ns"]/1e9,
                "mean_seconds": row["wall_ns"]/row["calls"]/1e9, "min_seconds": row["min_ns"]/1e9,
                "max_seconds": row["max_ns"]/1e9} for name,row in self.rows.items()},
            "unavailable_regions": list(self.skipped)}

    def report(self):
        return self.summary()

    def write_report(self, path):
        from pathlib import Path
        from .scenes.generator import write_new_json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_new_json(path, self.summary())

    def close(self):
        global _ACTIVE
        for owner, attribute, original, owned in reversed(self.restores):
            if owned:
                setattr(owner, attribute, original)
            else:
                delattr(owner, attribute)
        self.restores.clear()
        if _ACTIVE is self:
            _ACTIVE = self.previous

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def install_native_wall_profile(backend, *, fine_contacts=False):
    """Install after start_episode; call close() after the short diagnostic."""
    global _ACTIVE
    profile = NativeWallProfile(fine_contacts=fine_contacts)
    profile.previous, _ACTIVE = _ACTIVE, profile
    profile.wrap(backend.world, "step", "world_step_including_contact_callbacks")
    profile.wrap(backend, "_record_step_contacts", "contact_callback_report_handler_including_copy")
    profile.wrap(backend, "_native_drive_targets", "native_effort_readback_including_validation")
    profile.wrap(backend, "_balance_step", "g1_balance_step_including_inference_and_efforts")
    profile.wrap(backend, "_observation", "policy_boundary_observation")
    profile.wrap(backend.robot, "get_applied_joint_efforts", "SDK_applied_effort_readback")
    controller = getattr(backend, "balance_controller", None)
    if controller is not None:
        profile.wrap(controller, "compute_efforts", "g1_motor_law_compute_efforts")
        profile.wrap(controller, "control_tick", "g1_controller_control_tick")
        profile.wrap(controller, "apply_efforts", "g1_compute_and_submit_efforts")
    from . import tote_native_journal
    profile.wrap(tote_native_journal, "copy_contact_report", "SDK_contact_report_copy")
    for identity, station in getattr(backend, "elevation_stations", {}).items():
        profile.wrap(station, "state", identity+":station_native_readback")
        profile.wrap(station, "step", identity+":station_drive_step_including_readback")
        profile.wrap(station, "check_motion", identity+":station_guard_including_readback")
    backend.diagnostic_wall_profile = profile
    return profile


install_native_diagnostics = install_native_wall_profile
