"""Length-prefixed JSON wire protocol for the FEDE worker socket.

Messages are deliberately small control records.  Large arrays are written by
the worker into an attempt bundle and referenced by path in the JSON record.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .ids import canonical_bytes
from .version import PROTOCOL_VERSION

HEADER = struct.Struct(">I")
DEFAULT_MAX_FRAME = 64 * 1024 * 1024


class WireError(ValueError):
    """Malformed or oversized protocol frame."""


def make_message(
    kind: str,
    payload: dict[str, Any] | None = None,
    *,
    request_id: str | None = None,
    message_type: str = "request",
) -> dict[str, Any]:
    """Build a protocol message while adding required version metadata."""

    result: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "type": message_type,
        "kind": kind,
    }
    if request_id is not None:
        result["request_id"] = request_id
    if payload:
        result.update(payload)
    return result


def encode_message(message: dict[str, Any], *, max_frame: int = DEFAULT_MAX_FRAME) -> bytes:
    if not isinstance(message, dict):
        raise TypeError("wire messages must be dictionaries")
    body = canonical_bytes(message)
    if len(body) > max_frame:
        raise WireError("message exceeds frame limit")
    return HEADER.pack(len(body)) + body


def decode_message(frame: bytes, *, max_frame: int = DEFAULT_MAX_FRAME) -> dict[str, Any]:
    if len(frame) < HEADER.size:
        raise WireError("truncated frame header")
    (size,) = HEADER.unpack(frame[: HEADER.size])
    if size > max_frame:
        raise WireError("message exceeds frame limit")
    if len(frame) != HEADER.size + size:
        raise WireError("frame length does not match header")
    try:
        value = json.loads(frame[HEADER.size :].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WireError("invalid JSON frame") from exc
    if not isinstance(value, dict):
        raise WireError("wire payload must be a JSON object")
    if value.get("protocol_version") != PROTOCOL_VERSION:
        raise WireError("unsupported protocol version")
    return value


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("socket closed while reading a frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket, *, max_frame: int = DEFAULT_MAX_FRAME) -> dict[str, Any]:
    header = _recv_exact(sock, HEADER.size)
    (size,) = HEADER.unpack(header)
    if size > max_frame:
        raise WireError("message exceeds frame limit")
    return decode_message(header + _recv_exact(sock, size), max_frame=max_frame)


def send_message(
    sock: socket.socket, message: dict[str, Any], *, max_frame: int = DEFAULT_MAX_FRAME
) -> None:
    sock.sendall(encode_message(message, max_frame=max_frame))


async def read_message(
    reader: asyncio.StreamReader, *, max_frame: int = DEFAULT_MAX_FRAME
) -> dict[str, Any]:
    header = await reader.readexactly(HEADER.size)
    (size,) = HEADER.unpack(header)
    if size > max_frame:
        raise WireError("message exceeds frame limit")
    return decode_message(header + await reader.readexactly(size), max_frame=max_frame)


async def write_message(
    writer: asyncio.StreamWriter, message: dict[str, Any], *, max_frame: int = DEFAULT_MAX_FRAME
) -> None:
    writer.write(encode_message(message, max_frame=max_frame))
    await writer.drain()


Handler = Callable[[dict[str, Any]], dict[str, Any] | Awaitable[dict[str, Any]]]


async def serve_unix(
    path: str | os.PathLike[str], handler: Handler, *, max_frame: int = DEFAULT_MAX_FRAME
) -> asyncio.AbstractServer:
    """Start a small request/response AF_UNIX server.

    The returned server is owned by the caller and can be closed normally.  A
    client connection is handled sequentially, matching the worker contract.
    """

    socket_path = Path(path)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        socket_path.unlink()
    except FileNotFoundError:
        pass

    async def client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                try:
                    request = await read_message(reader, max_frame=max_frame)
                except asyncio.IncompleteReadError:
                    break
                response = handler(request)
                if asyncio.iscoroutine(response):
                    response = await response
                if not isinstance(response, dict):
                    response = {"ok": True, "result": response}
                response.setdefault("protocol_version", PROTOCOL_VERSION)
                if request.get("request_id") is not None:
                    response.setdefault("request_id", request["request_id"])
                response.setdefault("type", "response")
                await write_message(writer, response, max_frame=max_frame)
        finally:
            writer.close()
            await writer.wait_closed()

    return await asyncio.start_unix_server(client, path=str(socket_path))


async def open_unix(
    path: str | os.PathLike[str], *, max_frame: int = DEFAULT_MAX_FRAME
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Open a FEDE AF_UNIX client connection."""

    return await asyncio.open_unix_connection(str(path))


class WireClient:
    """Async request client for a single worker connection."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self._counter = 0

    @classmethod
    async def connect(cls, path, **kwargs):
        return cls(*(await open_unix(path, **kwargs)))

    async def request(self, kind, payload=None, *, timeout=None):
        self._counter += 1
        request_id = f"req-{self._counter}"
        await write_message(self.writer, make_message(kind, payload, request_id=request_id))
        read = read_message(self.reader)
        response = await asyncio.wait_for(read, timeout=float(timeout)) if timeout else await read
        if response.get("request_id") not in (None, request_id):
            raise WireError("response request_id mismatch")
        if response.get("ok") is False:
            raise WireError(response.get("error", {}).get("message", "worker request failed"))
        return response.get("result", response)

    async def close(self):
        self.writer.close()
        await self.writer.wait_closed()
