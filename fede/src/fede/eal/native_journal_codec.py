"""Lossless transport for canonical native JSONL, with durable command frames.

Each zstd frame contains one command's begin/apply/step/commit records. Finishing
the frame precedes the commit fsync. Readers never promote a commit from an
incomplete frame, even if its JSON happened to reach the decompressor.
"""
from __future__ import annotations

import json
from pathlib import Path

JSONL = "jsonl"
ZSTD = "zstd_command_frames_v1"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def validate_codec(codec):
    if codec not in {JSONL, ZSTD}:
        raise ValueError("unsupported native journal codec: " + str(codec))
    return codec


validate_journal_codec = validate_codec


def journal_filename(codec):
    return "native_steps.jsonl.zst" if validate_codec(codec) == ZSTD else "native_steps.jsonl"


def detect_codec(path):
    with Path(path).open("rb") as stream:
        prefix = stream.read(4)
    # An empty compressed journal has no rows; the explicit suffix preserves
    # its transport identity without manufacturing a native action.
    return ZSTD if prefix == ZSTD_MAGIC or not prefix and str(path).endswith(".zst") else JSONL


class IncompleteNativeFrame(ValueError):
    pass


class CommandFrameWriter:
    def __init__(self, path):
        import zstandard
        self.stream = Path(path).open("xb")
        self.compressor = zstandard.ZstdCompressor(level=1, write_checksum=True)
        self.frame = None

    @property
    def closed(self):
        return self.stream.closed

    def write(self, text):
        import zstandard
        if self.frame is None:
            self.frame = self.compressor.compressobj()
        raw = text.encode("utf-8")
        self.stream.write(self.frame.compress(raw))
        self.stream.write(self.frame.flush(zstandard.COMPRESSOBJ_FLUSH_BLOCK))
        return len(text)

    def finish_frame(self):
        if self.frame is not None:
            self.stream.write(self.frame.flush())
            self.frame = None

    def flush(self):
        self.stream.flush()

    def fileno(self):
        return self.stream.fileno()

    def close(self):
        self.finish_frame()
        self.stream.close()


def journal_lines(path):
    """Yield the original UTF-8 JSONL bytes; memory is bounded by one command."""
    if detect_codec(path) == JSONL:
        with Path(path).open("rb") as stream:
            yield from stream
        return
    import zstandard
    with Path(path).open("rb") as stream:
        decoder, decoded, frame_started = None, bytearray(), False
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                break
            while chunk:
                if decoder is None:
                    decoder = zstandard.ZstdDecompressor().decompressobj()
                    frame_started = True
                try:
                    decoded.extend(decoder.decompress(chunk))
                except zstandard.ZstdError as exc:
                    raise ValueError("native journal zstd frame is corrupt") from exc
                if decoder.eof:
                    yield from bytes(decoded).splitlines(keepends=True)
                    chunk, decoder, decoded, frame_started = decoder.unused_data, None, bytearray(), False
                else:
                    break
        if frame_started:
            # Retain the decoded prefix for diagnostics. A commit row without
            # its checked frame footer can never become a committed action.
            for raw in bytes(decoded).splitlines(keepends=True):
                if raw.endswith(b"\n"):
                    try:
                        if json.loads(raw).get("phase") == "commit":
                            continue
                    except (ValueError, AttributeError):
                        pass
                    yield raw
            raise IncompleteNativeFrame("incomplete_zstd_command_frame")
