"""Contract tests plus mandatory real-process checks when the worker is configured."""

import json
import os
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import psutil

from slai_engine.api.contracts.requests import Control, Distance, Request, Scope
from slai_engine.api.contracts.responses import Response, Stopped
from slai_engine.api.transport.client import receive, send
from slai_engine.api.transport.server import Session, authenticate
from slai_engine.domain.contracts.asset import ArtifactRef
from slai_engine.domain.contracts.project import Handle, Manifest
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import digest

from slai_engine.integrations.slai.client import State, Worker
from slai_engine.projects.project_manager import Project
from slai_engine.settings import load_settings


def open_handles():
    if os.name == "nt":
        return psutil.Process().num_handles()
    return len(os.listdir("/proc/self/fd"))


def suspend(pid):
    psutil.Process(pid).suspend()


def query():
    return Distance(
        op="spatial.distance", source=(1.0, 2.0, 3.0), target=(3.0, 5.0, 9.0)
    )


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.project = Project.create(self.root / "one")
        self.settings = load_settings(project=self.project.root)
        self.worker = Worker(self.project, self.settings, None, None, None)
        self.scope = Scope(
            project=uuid4(), revision=1, run=uuid4(), workspace="diagnostic"
        )
        self.header = dict(
            protocol=1,
            seq=1,
            session=uuid4(),
            scope=self.scope,
            request=uuid4(),
            deadline_ns=time.monotonic_ns() + 10**9,
        )

    def test_artifact_integrity_and_isolation(self):
        p = self.project
        ref = ArtifactRef(artifact_id=uuid4(), revision=1, sha256=digest(b"data"))
        handle = Handle(
            project=p.manifest.project,
            revision=1,
            reference=ref,
            producer=uuid4(),
            size=4,
        )
        obj = p.root / "objects" / ref.sha256
        obj.parent.mkdir()
        obj.write_bytes(b"data")
        with self.assertRaises(EngineError):
            p.resolve(handle)
        manifest = p.manifest.model_copy(update={"artifacts": (handle,)})
        path = p.root / "project.json"
        path.write_text(manifest.model_dump_json())
        with self.assertRaises(EngineError):
            p.validate()
        opened = Project(p.root)
        self.assertEqual(opened.resolve(handle), b"data")
        other = Project.create(self.root / "two")
        with self.assertRaises(EngineError):
            other.resolve(handle)
        obj.write_bytes(b"evil")
        with self.assertRaises(EngineError):
            opened.resolve(handle)
        if os.name == "posix":
            obj.unlink()
            obj.symlink_to(path)
            with self.assertRaises(EngineError):
                opened.resolve(handle)
        with self.assertRaises(ValueError):
            ArtifactRef(artifact_id=uuid4(), revision=1, sha256="../secret")
        with self.assertRaises(ValueError):
            Manifest(
                version=1,
                project=other.manifest.project,
                revision=1,
                artifacts=(handle,),
            )
        opened.close()
        with self.assertRaises(EngineError):
            opened.validate()
        path.write_text('{"version":2}')
        with self.assertRaises(EngineError):
            Project(p.root)

    def test_invalid_operation(self):
        for op in ("exec", "spatial.perform_task", "../stop"):
            with self.assertRaises(ValueError):
                Request(**self.header, kind="request", body={"op": op})
        for bad in (float("nan"), 1e50, True, "0"):
            with self.assertRaises(ValueError):
                Distance(
                    op="spatial.distance",
                    source=(bad, 0.0, 0.0),
                    target=(0.0, 0.0, 0.0),
                )

    def test_duplicate_and_wrong_session(self):
        s = Session()
        hello = Request(**self.header, kind="request", body=self.worker.hello)
        s.accept(hello)
        with self.assertRaises(EngineError):
            s.accept(hello)
        req = hello.model_copy(update={"seq": 2, "body": query()})
        for wrong in (
            {"session": uuid4()},
            {"scope": self.scope.model_copy(update={"run": uuid4()})},
            {"seq": 3},
            {"deadline_ns": 1},
        ):
            with self.assertRaises(EngineError):
                s.accept(req.model_copy(update=wrong))
        s.accept(req)
        with self.assertRaises(EngineError):
            s.accept(req)

    def test_wrong_protocol(self):
        raw = json.dumps({"protocol": 2}).encode()
        a, b = socket.socketpair()
        with a, b:
            a.sendall(struct.pack("!I", len(raw)) + raw)
            with self.assertRaises(EngineError):
                receive(b, time.monotonic_ns() + 10**9)

    def test_bad_frames(self):
        for raw in (b"{", b'{"protocol":1,"protocol":1}', b"{}", b"\xff", b""):
            with self.subTest(raw=raw):
                a, b = socket.socketpair()
                with a, b:
                    a.sendall(struct.pack("!I", len(raw) or 65537) + raw)
                    with self.assertRaises(EngineError) as fault:
                        receive(b, time.monotonic_ns() + 10**9)
                    self.assertEqual(fault.exception.code, "transport")

    def test_wrong_peer_and_stale_response(self):
        a, b = socket.socketpair()
        with a, b:
            with self.assertRaises(EngineError):
                authenticate(a)
            self.worker.channel = b
            self.worker.seq = 0
            self.worker.session = uuid4()
            self.worker.scope = self.scope
            send(a, Response(**self.header, kind="response", body=Stopped(op="stop")))
            with self.assertRaises(EngineError) as exc:
                self.worker._exchange(Control(op="stop"), 1)
            self.assertEqual(exc.exception.code, "transport")


@unittest.skipUnless(
    os.getenv("SLAI_WORKER_PYTHON"),
    "set SLAI_WORKER_PYTHON and SLAI_ROOT",
)
class RealWorker(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.base = base
        self.key = base / "key"
        self.key.write_text(os.urandom(32).hex())
        self.key.chmod(0o600)
        self.p = Project.create(base / "demo")
        self.w = Worker(
            self.p,
            load_settings(project=self.p.root),
            Path(os.environ["SLAI_ROOT"]),
            Path(os.environ["SLAI_WORKER_PYTHON"]),
            base / "state",
            self.key,
        )
        self.addCleanup(self.w.stop)

    def test_governed_request_denial_shutdown(self):
        w = self.w
        if os.name == "nt":
            # Socket and security libraries open permanent handles on first use.
            w.start()
            w.stop()
        count = open_handles()
        self.assertIs(w.start(), w.start())
        self.assertEqual(w.state, State.READY, w.report)
        self.assertIn("spatial", w.report.registered)
        self.assertEqual(w.report.capabilities["communication"].status, "unavailable")
        self.assertEqual(w.call(query()).distance, 7.0)
        accepted = str(w.last_request)
        self.policy = w.report.policy
        proc = w.process
        for op in ("document.write", "learning.train"):
            with self.assertRaises(EngineError) as exc:
                w.call(Control(op=op))
            self.assertEqual(exc.exception.code, "permission")
        self.assertEqual(w.call(Control(op="health")).pid, proc.pid)
        self.assertEqual(set(os.listdir(self.p.root)), {"sengine.yaml", "project.json"})
        self.assertNotIn("src", sys.modules)
        w.stop()
        w.stop()
        self.assertEqual(proc.returncode, 0)
        del proc  # A finished Popen still owns process handles on Windows.
        self.assertEqual(open_handles(), count)
        ledger = w.directory / "data/governance/decisions.db"
        with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(
                "select decision, policy_version from decisions where request_id=?",
                (accepted,),
            ).fetchall()
        self.assertEqual(rows, [("ALLOW", self.policy)])

    def test_worker_use_loads_no_toolkit(self):
        # A fresh interpreter, because other tests in this process may load Qt.
        code = """
import sys
from pathlib import Path
from slai_engine.api.contracts.requests import Control
from slai_engine.integrations.slai.client import Worker
from slai_engine.projects.project_manager import Project
from slai_engine.settings import load_settings
base, root, python = map(Path, sys.argv[1:])
project = Project.create(base / "fresh")
worker = Worker(project, load_settings(project=project.root), root, python, base / "fresh-state", base / "key")
try:
    worker.start()
    assert worker.call(Control(op="health")).pid == worker.process.pid
finally:
    worker.stop()
loaded = {"src", "PyQt5", "PySide6"} & sys.modules.keys()
assert not loaded, loaded
"""
        done = subprocess.run(
            [sys.executable, "-c", code, str(self.base),
             os.environ["SLAI_ROOT"], os.environ["SLAI_WORKER_PYTHON"]],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_simulation(self):
        from slai_engine.api.endpoints.world import DropSession
        from slai_engine._native import Conflict
        self.w.start()
        session=DropSession(self.w)
        self.addCleanup(session.close)
        mask=(True,True,True)
        session.request(1.,mask)
        proposal=session.proposal()
        self.assertEqual(proposal.action,2)
        self.assertEqual(session.executed,())
        snapshot=session.commit(proposal,mask)
        self.assertAlmostEqual(snapshot.poses[1].world[3],proposal.predicted_x,delta=1e-12)
        self.assertEqual(session.executed,(2,))
        with self.assertRaises(Conflict):session.commit(proposal,mask)
        session.request(1.,mask)
        with self.assertRaises(EngineError):session.commit(session.proposal(),(True,False,False))
        session.request(1.,mask)
        session.world.reset()
        with self.assertRaises(Conflict):session.commit(session.proposal(),mask)
        self.assertEqual(session.world.snapshot().stamp.tick,0)

    def test_wrong_checkout(self):
        self.w.root = self.base / "unrelated"
        self.w.root.mkdir()
        with self.assertRaises(EngineError) as err:
            self.w.start()
        self.assertEqual(err.exception.code, "version")
        self.assertIsNone(self.w.process)

    def test_absent_key(self):
        self.w.key = None
        report = self.w.start()
        self.assertEqual(report.capabilities["spatial.distance"].status, "unavailable")
        with self.assertRaises(EngineError):
            self.w.call(query())

        from slai_engine.api.contracts.requests import Rollout
        with self.assertRaises(EngineError):
            self.w.call(Rollout(op="simulation.rollout",world=1,run=1,revision=1,actions=(0,)))

    def test_incompatible_handshake_and_rollback(self):
        for changes in (
            {"version": "unsupported"},
            {"commit": "0" * 40},
            {"schema_hash": "0" * 64},
            {"sgeo": "9"},
        ):
            w = Worker(
                self.p,
                load_settings(),
                self.w.root,
                self.w.python,
                self.w.directory,
                self.key,
            )
            w.hello = w.hello.model_copy(update=changes)
            with self.assertRaises(EngineError) as exc:
                w.start()
            self.assertEqual(exc.exception.code, "version")
            self.assertIsNone(w.process)
            self.assertIsNone(w.channel)

    def test_kill_restart_budget(self):
        w = self.w
        w.start()
        session = w.session
        for attempt in range(2):
            proc = w.process
            proc.kill()
            proc.wait(timeout=3)
            with self.assertRaises(EngineError):
                w.call(query())
            self.assertEqual(w.state, State.FAILED)
            if attempt == 0:
                w.start()
                self.assertNotEqual(w.session, session)
                self.assertEqual(w.call(query()).distance, 7.0)
        with self.assertRaises(EngineError):
            w.start()

    def test_hang_timeout_and_cancel(self):
        w = self.w
        for cancel in (False, True):
            w.timeout = 30
            w.start()
            proc = w.process
            suspend(proc.pid)
            w.timeout = 2 if cancel else 0.15
            timer = threading.Timer(0.1, w.cancel)
            if cancel:
                timer.start()
            with self.assertRaises(EngineError) as error:
                w.call(query())
            self.assertEqual(error.exception.code, "cancel" if cancel else "timeout")
            self.assertIsNotNone(proc.poll())

    def test_start_has_its_own_limit(self):
        w = self.w
        w.timeout = 0.15  # shorter than any start, and not the limit of one
        w.start()
        self.assertEqual(w.state, State.READY)
        w.timeout = 30
        w.stop()
        w.start_timeout = 0.05
        with self.assertRaises(EngineError) as error:
            w.start()
        self.assertEqual(error.exception.code, "timeout")
        self.assertEqual(w.state, State.FAILED)
        self.assertIsNone(w.process)
        w.start_timeout = 30
        w.root = w.root / "nowhere"
        for _ in range(3):  # one more attempt, and then still the cause of its failure
            with self.assertRaises(EngineError) as error:
                w.start()
            self.assertEqual(error.exception.code, "dependency")

    def test_installed_cli(self):
        args = [
            "--project",
            str(self.p.root),
            "--worker-python",
            str(self.w.python),
            "--slai-root",
            str(self.w.root),
            "--key-file",
            str(self.key),
            "--state-dir",
            str(self.w.directory),
        ]
        cli = [sys.executable, "-I", "-m", "slai_engine"]
        completed = subprocess.run(
            [*cli, "smoke", *args],
            cwd=self.base,
            capture_output=True,
            timeout=40,
            check=True,
        )
        result = json.loads(completed.stdout)
        self.assertEqual(result["result"]["distance"], 5.0)
        self.assertEqual(result["denied"]["error"]["code"], "permission")
        with subprocess.Popen(
            [*cli, "worker", *args],
            cwd=self.base,
            stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        ) as parent:
            watchdog = threading.Timer(40, parent.kill)
            watchdog.start()
            try:
                line = parent.stdout.readline()
            finally:
                watchdog.cancel()
            self.assertTrue(line)
            pid = json.loads(line)["pid"]
            if os.name == "nt":
                parent.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                parent.terminate()
            self.assertEqual(parent.wait(timeout=6), 130)
            self.assertFalse(psutil.pid_exists(pid))

    def test_artifact_request_and_substitution(self):
        raw = b'{"source":[1.0,2.0,3.0],"target":[3.0,5.0,9.0]}'
        ref = ArtifactRef(artifact_id=uuid4(), revision=1, sha256=digest(raw))
        h = Handle(
            project=self.p.manifest.project,
            revision=1,
            reference=ref,
            producer=uuid4(),
            size=len(raw),
        )
        obj = self.p.root / "objects" / ref.sha256
        obj.parent.mkdir()
        obj.write_bytes(raw)
        (self.p.root / "project.json").write_text(
            self.p.manifest.model_copy(update={"artifacts": (h,)}).model_dump_json()
        )
        self.w.project = Project(self.p.root)
        self.w.start()
        request = query().model_copy(update={"artifact": h})
        self.assertEqual(self.w.call(request).distance, 7.0)
        changed = request.model_copy(update={"source": (2.0, 2.0, 3.0)})
        for operation in (self.w.call, lambda body: self.w._exchange(body, 2)):
            with self.assertRaises(EngineError) as fault:
                operation(changed)
            self.assertEqual(fault.exception.code, "permission")

    def test_live_replay_closes_session(self):
        w = self.w
        w.start()
        proc = w.process
        send(
            w.channel,
            Request(
                protocol=1,
                seq=1,
                session=w.session,
                scope=w.scope,
                request=uuid4(),
                deadline_ns=time.monotonic_ns() + 10**9,
                kind="request",
                body=query(),
            ),
        )
        self.assertNotEqual(proc.wait(timeout=5), 0)
        with self.assertRaises(EngineError):
            w.call(query())

    def test_unsupported_modes(self):
        # The editor command needs its toolkit, so run it as if that were not installed.
        hide = "import sys, runpy; sys.modules['PySide6'] = None; sys.argv = ['sengine', {!r}]; "
        r = subprocess.run(
            [sys.executable, "-I", "-c",
             hide.format("editor") + "runpy.run_module('slai_engine', run_name='__main__')"],
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(json.loads(r.stderr)["error"]["code"], "capability")
