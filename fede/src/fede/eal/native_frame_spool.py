"""Lossless camera retention with one frame resident per native camera stream.

The spool is the single writer of camera pixels. A frame is encoded once into
its final on-disk representation and the sealed bundle hard-links that file
instead of re-encoding the same array, so one native cell stores its RGB-D
evidence once rather than twice.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
from collections.abc import Sequence
from pathlib import Path

import numpy as np


class DiskFrameSpool(Sequence):
    """List-compatible frame metadata; pixel arrays live in a Public run path.

    The spool writes each frame once, in the exact representation the sealed
    bundle stores, so the bundle can hard-link that file instead of
    re-encoding the same array. No historical frame is discarded. Iteration
    loads one array at a time, and existing encoders may still batch a small
    number for parallel sealing.
    """
    def __init__(self, directory, encoder=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self._index = []
        self._latest = None
        self._encoder = encoder if encoder is not None else encode_for_reference

    def __len__(self):
        return len(self._index)

    @property
    def resident_pixel_bytes(self):
        return 0 if self._latest is None else self._latest.nbytes

    def append(self, item):
        relative, pixels = item
        if not isinstance(relative, str) or not relative:
            raise ValueError("frame spool requires a nonempty evidence reference")
        pixels = np.array(pixels, copy=True)
        if pixels.dtype.hasobject:
            raise ValueError("native pixel arrays cannot contain Python objects")
        number = len(self._index)
        payload = self._encoder(relative, pixels)
        path = self.directory / f"frame_{number:09d}{_suffix(relative)}"
        partial = path.with_name(path.name + ".partial")
        # A quota failure propagates. Never fall back to Personal or silently
        # retain the rest of the episode's arrays in memory.
        with partial.open("xb") as stream:
            stream.write(payload)
            stream.flush()
        os.link(partial, path)
        partial.unlink()
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        record = {"ref": relative, "path": path.name, "dtype": str(pixels.dtype),
                  "shape": list(pixels.shape), "pixel_sha256": digest}
        with (self.directory / "index.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        self._index.append(record)
        pixels.flags.writeable = False
        self._latest = pixels

    def encoded_paths(self):
        """Yield ``(relative, spool_path)`` for the bytes the bundle stores.

        The bundle links these files, so the same pixels are encoded once and
        stored once for the whole episode.
        """
        for record in self._index:
            yield record["ref"], self.directory / record["path"]

    def __getitem__(self, index):
        if isinstance(index, slice):
            raise TypeError("frame spool slices may load unbounded pixels; use iteration")
        if not isinstance(index, int):
            raise TypeError("frame index must be an integer")
        size = len(self)
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise IndexError(index)
        record = self._index[index]
        if index == size - 1:
            pixels = self._latest
        else:
            pixels = decode_payload(self.directory / record["path"], record)
            if (str(pixels.dtype) != record["dtype"] or list(pixels.shape) != record["shape"]
                    or hashlib.sha256(pixels.tobytes()).hexdigest() != record["pixel_sha256"]):
                raise ValueError("native frame spool pixels changed")
            pixels.flags.writeable = False
        return record["ref"], pixels


def _suffix(reference):
    """The bundle file extension the reference's payload is stored under."""
    return ".png" if reference.endswith(".png") else ".npy"


def encode_for_reference(reference, pixels):
    """Encode one frame in the representation its reference names.

    A ``.png`` reference stores a lossless RGB PNG; a ``.npy`` reference
    stores the raw floating image-plane array. The bytes are exactly what the
    sealed bundle stores, so the bundle can link them instead of re-encoding.
    """
    if reference.endswith(".png"):
        from PIL import Image
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        return buffer.getvalue()
    if reference.endswith(".npy"):
        buffer = io.BytesIO()
        np.save(buffer, pixels, allow_pickle=False)
        return buffer.getvalue()
    raise ValueError("native frame reference must name a PNG or NPY payload: " + reference)


def decode_payload(path, record):
    """Read back a spooled frame in its stored representation."""
    if path.suffix == ".png":
        from PIL import Image
        with Image.open(path) as image:
            image.load()
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    return np.load(path, allow_pickle=False)


def new_frame_store(stream):
    root = os.environ.get("FEDE_EAL_FRAME_SPOOL_DIR")
    if not root:
        return []
    if not stream or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_" for character in stream):
        raise ValueError("frame stream requires a simple unique name")
    return DiskFrameSpool(Path(root) / (stream + "_" + uuid.uuid4().hex))
