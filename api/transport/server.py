"""Session state for a single inherited connection."""

import time

from ...utils import host
from ...utils.engine_errors import EngineError
from ..contracts.requests import Hello, Request


def authenticate(sock):
    if not host.peer_is_parent(sock):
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
        if self.bound is not None:
            session, last = self.bound
            # Only the revision may move, and only forwards, as the host publishes.
            if (
                msg.session != session
                or msg.scope.revision < last.revision
                or msg.scope.model_copy(update={"revision": last.revision}) != last
            ):
                raise EngineError("permission")
        if not 0 < msg.deadline_ns - time.monotonic_ns() <= 3600 * 10**9:
            raise EngineError("timeout")
        self.bound = scope
        self.seq = msg.seq
