"""Durable command submission and per-physics-step contact evidence.

The journal records the owned step boundary. An interrupted command stays an
uncertain tail; reading it cannot manufacture an applied action or post state.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from .timing import timing_measure

SCHEMA = "fede.eal.tote_native_edge.v1"


class ToteNativeJournal:
    def __init__(self, path, *, codec="jsonl"):
        from .native_journal_codec import CommandFrameWriter, ZSTD, validate_codec
        self.path = Path(path)
        self.codec = validate_codec(codec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = CommandFrameWriter(self.path) if self.codec == ZSTD else self.path.open("x", encoding="utf-8")
        from .native_diagnostics import current_wall_profile
        self._diagnostics = current_wall_profile()

    @timing_measure("native.recording.tote_journal", category="native_recording")
    def write(self, phase, action_index, physics_tick, **payload):
        row = {"schema": SCHEMA, "phase": phase, "action_index": action_index,
               "physics_tick": physics_tick, **payload}
        if self._diagnostics is None:
            with timing_measure("native.recording.journal_serialize", category="native_recording") as measured:
                encoded = json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
                measured["metrics"]["bytes_serialized"] = len(encoded.encode("utf-8"))
            with timing_measure("native.recording.journal_write", category="native_recording"):
                self.stream.write(encoded)
                if phase == "commit" and self.codec != "jsonl":
                    self.stream.finish_frame()
                self.stream.flush()
            if phase != "step":
                with timing_measure("native.recording.journal_fsync", category="native_recording"):
                    os.fsync(self.stream.fileno())
        else:
            call = self._diagnostics.call
            encoded = call("journal_json_encode", json.dumps, row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
            call("journal_write", self.stream.write, encoded)
            if phase == "commit" and self.codec != "jsonl":
                call("journal_compression_finish_frame", self.stream.finish_frame)
            call("journal_flush", self.stream.flush)
            if phase != "step":
                call("journal_fsync_begin_apply_commit", os.fsync, self.stream.fileno())

    @timing_measure("native.recording.tote_journal_close", category="native_recording")
    def close(self):
        if not self.stream.closed:
            if self.codec != "jsonl":
                self.stream.finish_frame()
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.stream.close()


def committed_commands(path):
    """Yield validated commands, then one explicit uncertain tail if interrupted.

    Memory is bounded by one command's hold interval. Corrupt committed rows or
    gaps are errors, not an excuse to silently trim the source trajectory.
    """
    pending, next_index, last_tick = None, 0, None
    from .native_journal_codec import journal_lines, IncompleteNativeFrame
    def lines():
        try:
            yield from journal_lines(path)
        except IncompleteNativeFrame as exc:
            yield exc
    for line_number, raw in enumerate(lines(), 1):
        if isinstance(raw, IncompleteNativeFrame):
            yield {"committed": False, "reason": str(raw), "line": line_number,
                   "prefix_action_count": next_index, "pending": pending}
            return
        if not raw.endswith(b"\n"):
            yield {"committed": False, "reason": "partial_jsonl_line", "line": line_number,
                   "prefix_action_count": next_index, "pending": pending}
            return
        row = json.loads(raw)
        if row.get("schema") != SCHEMA or row.get("action_index") != next_index:
            raise ValueError("Native journal schema or action sequence differs")
        phase, tick = row["phase"], row["physics_tick"]
        if phase == "begin":
            if pending is not None or (last_tick is not None and tick != last_tick):
                raise ValueError("Native journal contains overlapping commands or a physics gap")
            pending = {"begin": row, "steps": []}
            last_tick = tick
        elif pending is None:
            raise ValueError("Native journal phase lacks a command begin")
        elif phase == "applied":
            if "applied" in pending or tick != last_tick:
                raise ValueError("Native apply is duplicated or occurred after an unrecorded step")
            pending["applied"] = row
        elif phase == "step":
            if "applied" not in pending or tick != last_tick + 1:
                raise ValueError("Native step lacks a matching apply or consecutive clock")
            pending["steps"].append(row)
            last_tick = tick
        elif phase == "commit":
            hold = pending["begin"]["clipped"]["hold_ticks"]
            executed = row.get("executed_hold_ticks", hold)
            if "executed_hold_ticks" in row:
                from .policy_rejection import validate_elevation_motion_stop
                if type(executed) is not int or type(hold) is not int or not 0 < executed < hold:
                    raise ValueError("native partial commit must retain its original longer hold")
                validate_elevation_motion_stop(row.get("early_stop"), tick=tick)
            elif "early_stop" in row:
                raise ValueError("native early stop lacks its actual physical tick count")
            if "applied" not in pending or len(pending["steps"]) != executed or tick != last_tick:
                raise ValueError("Native commit lacks complete applied physics steps")
            yield {"committed": True, **pending, "commit": row}
            pending = None
            next_index += 1
        else:
            raise ValueError("Unknown native journal phase: " + str(phase))
    if pending is not None:
        yield {"committed": False, "reason": "uncommitted_command", "prefix_action_count": next_index,
               "pending": pending}


def _copy_vec3(value):
    # carb.Float3 publicly supports slicing. list(value) uses sequence probing
    # and an IndexError sentinel at index3 across the C++ binding per vector.
    if len(value) != 3:
        raise ValueError("native contact vectors must contain exactly three values")
    copied = value[:]
    return copied if isinstance(copied, list) else list(copied)


def copy_contact_report(headers, data, friction_anchors=(), path_decoder=None):
    """Copy every ephemeral SDK6 fact before its callback lifetime ends."""
    from pxr import PhysicsSchemaTools
    from .native_diagnostics import current_wall_profile
    diagnostics = current_wall_profile()
    if diagnostics is not None and not diagnostics.fine_contacts:
        diagnostics = None
    def measured(name, function, *args):
        return diagnostics.call(name, function, *args) if diagnostics is not None else function(*args)
    def paths(header):
        stage = getattr(header, "stage_id", 0)
        decode = (lambda value: path_decoder(value, stage)) if path_decoder is not None else (
            lambda value: str(PhysicsSchemaTools.intToSdfPath(value)))
        return {name: decode(getattr(header, name)) for name in ("collider0", "collider1", "actor0", "actor1")}
    def point_fields(contact):
        return contact.position, contact.normal, contact.impulse, contact.separation
    def anchor_fields(anchor):
        return anchor.position, anchor.impulse
    result = []
    for header in headers:
        points = []
        for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
            contact = measured("contact_data_vector_index", data.__getitem__, index)
            position, normal, impulse, separation = measured("contact_point_field_getters", point_fields, contact)
            points.append({"position_m": measured("contact_vec3_copy", _copy_vec3, position),
                           "normal": measured("contact_vec3_copy", _copy_vec3, normal),
                           "impulse_Ns": measured("contact_vec3_copy", _copy_vec3, impulse), "separation_m": float(separation)})
        anchors = []
        for index in range(header.friction_anchors_data_offset,
                           header.friction_anchors_data_offset + header.num_friction_anchors_data):
            anchor = measured("friction_data_vector_index", friction_anchors.__getitem__, index)
            position, impulse = measured("friction_anchor_field_getters", anchor_fields, anchor)
            anchors.append({"position_m": measured("contact_vec3_copy", _copy_vec3, position),
                            "impulse_Ns": measured("contact_vec3_copy", _copy_vec3, impulse)})
        converted = measured("contact_header_path_decode", paths, header)
        result.append({"type": str(header.type), **converted,
                       "points": points, "friction_anchors": anchors})
    return result
