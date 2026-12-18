"""Session state for a single inherited connection."""

import os
import socket
import struct
import time

from ...utils.engine_errors import EngineError
from ..contracts.requests import Hello, Request


def authenticate(sock):
    pid, uid, gid = struct.unpack(
        "3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )
    if (
        sock.family != socket.AF_UNIX
        or pid != os.getppid()
        or uid != os.getuid()
        or gid != os.getgid()
    ):
        raise EngineError("authority")
    sock.set_inheritable(False)


class Session:
    def __init__(self):
        self.bound = None
        self.seq = 0

    def accept(self, msg):
        if (
            not isinstance(msg, Request)
            or msg.seq != self.seq + 1
            or isinstance(msg.body, Hello) != (self.seq == 0)
        ):
            raise EngineError("transport")
        scope = (msg.session, msg.scope)
        if self.bound is not None and scope != self.bound:
            raise EngineError("permission")
        if not 0 < msg.deadline_ns - time.monotonic_ns() <= 3600 * 10**9:
            raise EngineError("timeout")
        self.bound = scope
        self.seq = msg.seq
