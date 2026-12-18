"""Deadline applies to the whole frame, including partial reads."""

import struct
import time

from ...utils.engine_errors import EngineError
from ...utils.engine_helpers import MAX_BYTES, canonical_bytes, parse
from ..contracts.responses import WIRE


def remaining(end):
    seconds = (end - time.monotonic_ns()) / 1e9
    if seconds <= 0:
        raise EngineError("timeout")
    return seconds


def send(sock, record):
    data = canonical_bytes(record.model_dump(mode="json"))
    if len(data) > MAX_BYTES:
        raise EngineError("transport")
    sock.settimeout(remaining(record.deadline_ns))
    sock.sendall(struct.pack("!I", len(data)) + data)


def receive(sock, end):
    def exact(n):
        buf = bytearray()
        while len(buf) < n:
            sock.settimeout(remaining(end))
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EngineError("transport")
            buf.extend(chunk)
        return bytes(buf)

    (size,) = struct.unpack("!I", exact(4))
    if not 0 < size <= MAX_BYTES:
        raise EngineError("transport")
    try:
        raw = exact(size)
        obj = parse(raw, json_only=True, records=True)
        if type(obj.get("protocol")) is not int:
            raise ValueError
        return WIRE.validate_json(raw)
    except (ValueError, EngineError) as exc:
        if isinstance(exc, EngineError) and exc.code == "timeout":
            raise
        raise EngineError("transport") from exc
