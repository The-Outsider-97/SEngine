"""One private worker per open run. No implicit retries across session boundaries."""

import logging
import os
import socket
import subprocess
import sys
import threading
import time
from enum import Enum
from pathlib import Path
from uuid import uuid4

from ...api.contracts.requests import Control, Distance, Document, Request, Rollout, Scope
from ...api.contracts.responses import Failure, Health
from ...api.contracts.services import permitted
from ...api.events.event_types import Event
from ...api.transport.client import receive, send
from ...utils import host
from ...utils.engine_errors import EngineError
from ...utils.engine_helpers import canonical_bytes
from .capabilities import identity
from .governance import environment

log = logging.getLogger("sengine.worker")

EXIT_SECONDS = 10
QUEUE_SECONDS = 120  # how long one lab caller waits for the others


_running, _count = set(), threading.Lock()


def admit(worker, limit):
    """Count worker processes of this program against `security.max_workers`."""
    with _count:
        if len(_running - {worker}) >= limit:
            raise EngineError("conflict", reason="worker_limit")
        _running.add(worker)


def dismiss(worker):
    with _count:
        _running.discard(worker)


class State(str, Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    STOPPING = "stopping"
    FAILED = "failed"


class Worker:
    def __init__(
        self,
        project,
        settings,
        root,
        python,
        state_dir,
        key=None,
        *,
        edit_documents=False,
        lab=False,
        training=False,
    ):
        self.edit_documents = edit_documents is True
        # A lab session trains and experiments. It never sees documents, so it keeps the
        # project revision it started with while the operator goes on editing.
        self.lab = lab is True
        self.training = training is True
        if self.lab and self.edit_documents or self.training and not self.lab:
            raise EngineError("permission")
        self.transfer = None
        self.project = project
        self.hello = identity(settings.lock)
        self.timeout = settings.security.timeout_seconds
        self.start_timeout = settings.security.start_seconds
        self.limit = settings.security.max_workers
        self.root = root
        self.python = python
        self.directory = state_dir
        self.key = key
        self.state = State.STOPPED
        self.child = self.process = self.channel = self.report = None
        self.busy = threading.Lock()
        self.cancelled = threading.Event()
        self.restarts = 0
        self.fault = "capability"  # why the last start failed

    @property
    def mode(self):
        """What the process may do at most. It cannot be widened while the process runs."""
        if self.lab:
            return "train" if self.training else "lab"
        return "edit" if self.edit_documents else "read"

    def _exchange(self, body, timeout):
        self.seq += 1
        header = dict(
            protocol=1,
            session=self.session,
            request=uuid4(),
            scope=self.scope,
            seq=self.seq,
            deadline_ns=time.monotonic_ns() + int(timeout * 1e9),
        )
        msg = Request(**header, kind="request", body=body)
        log.info("request=%s op=%s seq=%s", msg.request, body.op, self.seq)
        try:
            send(self.channel, msg)
            verified = False
            while True:
                answer = receive(self.channel, msg.deadline_ns)
                if answer.model_dump(
                    exclude={"kind", "body", "op", "stage"}
                ) != msg.model_dump(exclude={"kind", "body"}):
                    raise EngineError("transport")
                if isinstance(answer, Event):
                    if body.op != "hello" or verified:
                        raise EngineError("transport")
                    verified = True
                    log.info(
                        "verified request=%s commit=%s schema=%s",
                        msg.request,
                        body.commit,
                        body.schema_hash,
                    )
                    continue
                if answer.kind != "response":
                    raise EngineError("transport")
                result = answer.body
                if isinstance(result, Failure) and result.attempted == body.op:
                    raise EngineError(result.code, "runtime", msg.request, reason=result.reason)
                if result.op != body.op or body.op == "hello" and not verified:
                    raise EngineError("transport")
                if isinstance(result, Health):
                    if (
                        result.identity != self.hello
                        or result.pid != self.process.pid
                        or result.executable != str(self.python)
                        or "spatial.distance" not in result.capabilities
                    ):
                        raise EngineError("version")
                self.last_request = msg.request
                return result
        except (OSError, EngineError) as exc:
            code = (
                "cancel"
                if self.cancelled.is_set()
                else exc.code
                if isinstance(exc, EngineError)
                else "timeout"
                if isinstance(exc, TimeoutError)
                else "transport"
            )
            log.warning("request=%s op=%s code=%s", msg.request, body.op, code)
            raise EngineError(code, "runtime", msg.request, reason=getattr(exc, "reason", None)) from exc

    def start(self):
        if not self.busy.acquire(False):
            raise EngineError("conflict")
        try:
            manifest = self.project.validate()
            if self.process is not None:
                if (
                    self.process.poll() is None
                    and not self.cancelled.is_set()
                    and self.scope.revision <= manifest.revision
                ):
                    # The project only validates at revisions this process published.
                    if not self.lab:
                        self.scope = self.scope.model_copy(
                            update={"revision": manifest.revision}
                        )
                    return self.report
                self._dispose()
                self.state = State.FAILED
            if self.state == State.FAILED:
                if self.restarts >= 1:
                    raise EngineError(self.fault)  # the cause, not that the attempts are used up
                self.restarts += 1
            self.state = State.STARTING
            self.cancelled.clear()
            admit(self, self.limit)
            self.session = uuid4()
            self.seq = 0
            self.scope = Scope(
                project=manifest.project,
                revision=manifest.revision,
                run=self.project.run,
                workspace="lab" if self.lab else "diagnostic",
            )
            if (
                not self.root
                or not self.python
                or not self.root.is_absolute()
                or not self.python.is_absolute()
                or not self.python.is_file()
                or not self.root.is_dir()
            ):
                raise EngineError("dependency")
            if (
                str(self.python) == sys.executable
                or self.python.parent.parent.resolve() == Path(sys.prefix).resolve()
            ):
                raise EngineError("configuration")
            if self.python.is_relative_to(
                self.project.root
            ) or self.root.resolve().is_relative_to(self.project.root):
                raise EngineError("permission")
            if self.directory.resolve().is_relative_to(self.project.root) or (
                self.key and self.key.resolve().is_relative_to(self.project.root)
            ):
                raise EngineError("permission")
            env = environment(self.directory, self.key)
            self.transfer = host.transfer_file(self.directory)
            self.child = host.Child(
                self.python,
                "slai_engine_worker.bootstrap",
                [str(self.root), self.mode],
                cwd=self.directory,
                env=env,
                transfer=self.transfer,
            )
            self.channel, self.process = self.child.channel, self.child.process
            if self.cancelled.is_set():
                raise EngineError("cancel")
            self.report = self._exchange(self.hello, self.start_timeout)
            self.state = (
                State.READY
                if self.report.capabilities["governance"].status == "ready"
                else State.DEGRADED
            )
            return self.report
        except BaseException as exc:
            if isinstance(exc, EngineError):
                self.fault = exc.code
            self._dispose()
            self.state = State.FAILED
            raise
        finally:
            self.busy.release()

    def call(self, body: Distance | Rollout | Control, timeout=None):
        # Lab callers share the session and take turns. Others must not overlap.
        if not self.busy.acquire(self.lab, *([QUEUE_SECONDS] if self.lab else [])):
            raise EngineError("conflict")
        try:
            service = permitted(body, self.mode)
            # The two closed operations travel too, so that the worker's own refusal stays testable.
            closed = isinstance(body, Control) and body.op in ("learning.train", "document.write")
            if (self.state not in (State.READY, State.DEGRADED) or isinstance(body, Document)
                    or not (closed or service)):
                raise EngineError("permission")
            if not self.lab and self.project.validate().revision != self.scope.revision:
                raise EngineError("conflict")
            if isinstance(body, Distance) and body.artifact:
                points = canonical_bytes(
                    body.model_dump(mode="json", include={"source", "target"})
                )
                if (
                    len(points) != body.artifact.size
                    or self.project.resolve(body.artifact) != points
                ):
                    raise EngineError("permission")
            reply = self._exchange(body, timeout or service and service.seconds or self.timeout)
            if service and type(reply) is not service.reply:
                raise EngineError("transport")
            if isinstance(reply, Health):
                self.report = reply
            return reply
        except BaseException as exc:
            # The worker keeps its session after these refusals.
            refused = ("permission", "capability", *(("conflict", "asset") if self.lab else ()))
            if not isinstance(exc, EngineError) or exc.code not in refused:
                self._dispose()
                self.state = State.FAILED
            raise
        finally:
            self.busy.release()

    def cancel(self):
        self.cancelled.set()
        sock = self.channel
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _dispose(self):
        if self.transfer is not None:
            os.close(self.transfer)
            self.transfer = None
        if self.channel:
            self.channel.close()
            self.channel = None
        if self.child:
            self.child.kill()
            self.child = self.process = None
        self.report = None
        dismiss(self)

    def stop(self):
        if not self.busy.acquire(False):
            self.cancel()
            if not self.busy.acquire(timeout=4):
                raise EngineError("timeout")
        try:
            self.state = State.STOPPING
            if (
                self.process
                and self.process.poll() is None
                and not self.cancelled.is_set()
            ):
                self._exchange(Control(op="stop"), min(2, self.timeout))
                try:
                    # The reply is in. Only interpreter shutdown is left, slow on a cold machine.
                    began = time.monotonic()
                    status = self.process.wait(timeout=EXIT_SECONDS)
                    if time.monotonic() - began > 1:
                        log.warning("worker exit took %.1f s", time.monotonic() - began)
                except subprocess.TimeoutExpired as exc:
                    raise EngineError("timeout") from exc
                if status != 0:
                    raise EngineError("transport")
        finally:
            try:
                self._dispose()
                self.state = State.STOPPED
            finally:
                self.busy.release()
