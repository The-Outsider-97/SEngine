"""Route only validated, sequential requests. Faults terminate the session."""

import logging
import time

from slai_engine.api.contracts.responses import Capability, Failure, Response, Stopped
from slai_engine.api.events.event_types import Event
from slai_engine.api.transport.client import receive, send
from slai_engine.api.transport.server import Session, authenticate
from slai_engine.utils.engine_errors import EngineError

from .agents import Services


log = logging.getLogger("sengine.worker")


def serve(sock, verify, fd, mode):
    editable = mode == "edit"
    authenticate(sock)
    session = Session()
    from .documents import Verified

    verified = Verified()
    services = None
    try:
        while True:
            msg = receive(sock, time.monotonic_ns() + 3600 * 10**9)
            session.accept(msg)
            header = msg.model_dump(exclude={"body", "kind"})
            op = msg.body.op
            try:
                if op == "hello":
                    verify(msg.body)
                    send(sock, Event(**header, kind="event", op=op, stage="verified"))
                    services = Services(msg.body, mode)
                    services.start(msg)
                    if services.caps["governance"].status == "ready":
                        for name in (
                            "sgeo.inspect",
                            "sgeo.compile",
                            "sgeo.evaluate",
                            "sgeo.edit",
                            "sgeo.copy",
                        ):
                            enabled = name not in ("sgeo.edit", "sgeo.copy") or editable
                            services.caps[name] = Capability(
                                status="ready" if enabled else "unavailable",
                                reason="local document session"
                                if enabled
                                else "read-only session",
                            )
                    body = services.health(op)
                elif op == "stop":
                    services.close()
                    body = Stopped(op=op)
                elif op.startswith("sgeo."):
                    from .documents import dispatch

                    if services.caps["governance"].status != "ready":
                        raise EngineError("authority")
                    services.check_gate()
                    body = dispatch(
                        msg, fd, editable, services.identity.commit, verified
                    )
                else:
                    body = services.dispatch(msg)
            except Exception as exc:
                code = (
                    exc.code
                    if isinstance(exc, EngineError)
                    else "dependency"
                    if isinstance(exc, ImportError)
                    else "internal"
                )
                if code == "internal":
                    log.error("op=%s failed unexpectedly", op, exc_info=True)
                reason = exc.reason if isinstance(exc, EngineError) and exc.reason == "authored_source" else None
                body = Failure(op="error", attempted=op, code=code, reason=reason)
            send(sock, Response(**header, kind="response", body=body))
            if (
                op == "stop"
                or isinstance(body, Failure)
                and (
                    op == "hello"
                    or body.code
                    not in ("permission", "capability", "asset", "conflict")
                )
            ):
                return
    finally:
        if services:
            services.close()
