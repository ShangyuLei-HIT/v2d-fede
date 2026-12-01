"""RoboTwin/XPolicyLab trajectory export and loader smoke helpers.

The exporter deliberately keeps the native action stream as the source of
truth.  It writes the same top-level groups as RoboTwin's
``create_xpolicylab_hdf5`` helper so a downstream XPolicyLab loader can open a
CAP attempt without importing HomeBody or the simulator.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .ids import canonical_json
from .stream import read_stream


def _json_or_bytes(value: Any) -> Any:
    """Decode scalar HDF5 strings using XPolicyLab's convention."""

    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, np.ndarray) and value.dtype.kind in {"S", "U", "O"}:
        if value.size == 1:
            return _json_or_bytes(value.reshape(-1)[0])
        return value
    return value


def load_xpolicylab_hdf5(path: str | Path) -> dict[str, Any]:
    """Load the structural data used by XPolicyLab's v1 dataloader.

    Image decoding is intentionally omitted.  CAP's minimal Pass B stream has
    no camera frames, and XPolicyLab's own loader accepts an empty ``vision``
    group.  Keeping this function dependency-light also makes it usable from
    the Python 3.10 RoboTwin worker environment.
    """

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("h5py is required to load XPolicyLab HDF5") from exc

    def visit(node: Any) -> Any:
        if isinstance(node, h5py.Group):
            return {name: visit(node[name]) for name in node}
        return _json_or_bytes(node[()])

    with h5py.File(path, "r") as handle:
        return visit(handle)


def _stream_arrays(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, (str, Path)):
        return read_stream(source)
    return dict(source)


def export_robotwin_hdf5(
    source: str | Path | Mapping[str, Any],
    output: str | Path,
    *,
    attempt_id: str = "",
    status: str = "valid",
    outcome: str = "",
    instructions: Sequence[str] | None = None,
    frequency: int = 15,
    segments: Sequence[Mapping[str, Any]] | None = None,
    failure: Mapping[str, Any] | None = None,
    attempt_path: str = "",
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Export one native stream using RoboTwin/XPolicyLab's v1 layout.

    ``qpos`` is the observation state and ``drive_pos`` is the commanded
    target.  As in RoboTwin's converter, state and action contain ``T-1``
    rows, and action rows are shifted by one tick.  The generic
    ``arm_joint_states`` key is valid for single-arm data and avoids guessing
    left/right semantics from simulator joint names.
    """

    stream = _stream_arrays(source)
    qpos = np.asarray(stream.get("qpos", []), dtype=np.float32)
    drive_pos = np.asarray(stream.get("drive_pos", []), dtype=np.float32)
    if qpos.ndim == 1:
        qpos = qpos[:, None]
    if drive_pos.ndim == 1:
        drive_pos = drive_pos[:, None]
    if qpos.ndim != 2 or drive_pos.ndim != 2 or len(qpos) < 2:
        raise ValueError("a stream with at least two 2-D qpos/drive_pos rows is required")
    if qpos.shape != drive_pos.shape:
        raise ValueError("qpos and drive_pos must have the same shape")

    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    instruction_values = [str(item) for item in (instructions or ()) if str(item)] or [""]
    with _h5py_file(target) as handle:
        string_dtype = _h5py_string_dtype()
        handle.attrs["source_format"] = "RoboTwin"
        handle.attrs["source_path"] = "cap_native_stream"
        handle.create_dataset("data_format_version", data="v1.0", dtype=string_dtype)
        handle.create_dataset(
            "instructions",
            data=json.dumps(instruction_values, ensure_ascii=False),
            dtype=string_dtype,
        )
        handle.create_group("additional_info").create_dataset(
            "frequency", data=np.asarray(int(frequency), dtype=np.int32)
        )

        state = handle.create_group("state")
        action = handle.create_group("action")
        # Keep the XPolicyLab canonical key and generic native keys.  The
        # latter preserve fields useful to CAP diagnostics.
        state.create_dataset("arm_joint_states", data=qpos[:-1])
        action.create_dataset("arm_joint_states", data=drive_pos[1:])
        for name in ("qpos", "qvel", "drive_pos", "drive_vel", "qf"):
            values = np.asarray(stream.get(name, []), dtype=np.float32)
            if values.ndim == 1:
                values = values[:, None]
            if len(values) >= 2:
                state.create_dataset(name, data=values[:-1])
                action.create_dataset(name, data=values[1:])

        # XPolicyLab's reader treats this as optional, but creating it makes
        # the structural contract explicit for trajectory loaders.
        handle.create_group("vision")
        fede = handle.create_group("fede")
        # Preserve the control-flow and provenance labels needed to audit a
        # Pass-B export.  These keys are extra to XPolicyLab's schema and are
        # therefore kept under ``fede`` so native loaders can ignore them.
        for name in ("tick", "seg", "block_idx", "api_call_id"):
            values = stream.get(name)
            if values is None:
                continue
            array = np.asarray(values)
            if array.ndim == 0 or len(array) == 0:
                continue
            if array.dtype.kind in {"U", "S", "O"}:
                # h5py's variable-length UTF-8 dtype expects an object array;
                # passing NumPy's fixed-width ``<U`` array raises a conversion
                # error in recent h5py versions.
                fede.create_dataset(
                    name,
                    data=np.asarray(array.astype(str), dtype=object),
                    dtype=string_dtype,
                )
            else:
                fede.create_dataset(name, data=array)
        drive_target = stream.get("drive_target", stream.get("drive_pos"))
        if drive_target is not None:
            target_values = np.asarray(drive_target, dtype=np.float32)
            if target_values.ndim == 1:
                target_values = target_values[:, None]
            if target_values.ndim == 2 and len(target_values):
                fede.create_dataset("drive_target", data=target_values)
        if segments is None:
            segments = stream.get("segments")
        if segments is not None:
            fede.create_dataset(
                "segments",
                data=canonical_json(list(segments)),
                dtype=string_dtype,
            )
        if failure is None:
            failure = stream.get("failure")
        if failure is not None:
            fede.create_dataset(
                "failure",
                data=canonical_json(dict(failure)),
                dtype=string_dtype,
            )
        if provenance is None:
            provenance = stream.get("provenance")
        if provenance is not None:
            fede.create_dataset(
                "provenance",
                data=canonical_json(dict(provenance)),
                dtype=string_dtype,
            )
        fede.attrs["attempt_id"] = str(attempt_id)
        fede.attrs["status"] = str(status)
        fede.attrs["outcome"] = str(outcome)
        fede.attrs["attempt_path"] = str(attempt_path)
        fede.attrs["joint_names"] = str(stream.get("joint_names", ""))
    return target


def xpolicylab_dataloader_smoke(path: str | Path) -> dict[str, Any]:
    """Validate the minimum trajectory shape expected by XPolicyLab."""

    data = load_xpolicylab_hdf5(path)
    version = data.get("data_format_version")
    if version != "v1.0":
        raise ValueError(f"unsupported XPolicyLab version: {version!r}")
    if not isinstance(data.get("instructions"), list):
        raise TypeError("instructions must decode to a list")
    info = data.get("additional_info", {})
    frequency = int(np.asarray(info.get("frequency", 0)).reshape(-1)[0])
    state = data.get("state", {})
    action = data.get("action", {})
    if "arm_joint_states" not in state or "arm_joint_states" not in action:
        raise ValueError("state/action arm_joint_states are required")
    state_rows = int(np.asarray(state["arm_joint_states"]).shape[0])
    action_rows = int(np.asarray(action["arm_joint_states"]).shape[0])
    if state_rows != action_rows or state_rows < 1:
        raise ValueError("state/action must contain the same non-empty number of rows")
    return {
        "schema": "xpolicylab.xspark.v1.0",
        "rows": state_rows,
        "frequency": frequency,
        "instruction_count": len(data["instructions"]),
        "state_keys": sorted(state),
        "action_keys": sorted(action),
    }


class _h5py_file:
    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def __enter__(self):
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("h5py is required for XPolicyLab HDF5 export") from exc

        self.handle = h5py.File(self.path, "w")
        return self.handle

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:
            self.handle.close()


def _h5py_string_dtype():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("h5py is required for XPolicyLab HDF5 export") from exc

    return h5py.string_dtype(encoding="utf-8")


__all__ = [
    "export_robotwin_hdf5",
    "load_xpolicylab_hdf5",
    "xpolicylab_dataloader_smoke",
]
