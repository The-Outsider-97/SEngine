"""Operating-system guarantees behind private state, locks and worker lifetime."""

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import psutil
from slai_engine.integrations.slai.governance import environment
from slai_engine.projects.persistence import locked
from slai_engine.projects.project_manager import Project
from slai_engine.utils import host
from slai_engine.utils.engine_errors import EngineError


def expose(path, *, write=False):
    """Grant every local account access, as a careless administrator might."""
    if os.name == "nt":
        rights = "(M)" if write else "(R)"
        subprocess.run(
            ["icacls", str(path), "/grant", "*S-1-5-32-545:" + rights],
            check=True,
            capture_output=True,
        )
    else:
        path.chmod(path.stat().st_mode | (0o022 if write else 0o044))


class HostTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_private_directory(self):
        path = self.root / "a" / "state"
        host.private_directory(path, parents=True)
        self.assertTrue(host.protected(path, path.stat()))
        with self.assertRaises(FileExistsError):
            host.private_directory(path)
        expose(path)
        self.assertFalse(host.protected(path, path.stat()))
        self.assertTrue(host.protected(path, path.stat(), private=False))
        expose(path, write=True)
        self.assertFalse(host.protected(path, path.stat(), private=False))
        host.private_directory(path, exist_ok=True)
        self.assertFalse(host.protected(path, path.stat()), "must not repair silently")

    def test_environment_refuses_exposed_inputs(self):
        state, key = self.root / "state", self.root / "key"
        key.write_text("k" * 64)
        key.chmod(0o600)
        env = environment(state, key)
        self.assertEqual(env["SLAI_GOVERNANCE_MASTER_KEY_FILE"], str(key))
        self.assertFalse({"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"} & env.keys())
        expose(key)
        with self.assertRaises(EngineError) as error:
            environment(state, key)
        self.assertEqual(error.exception.code, "authority")
        expose(state)
        with self.assertRaises(EngineError) as error:
            environment(state, None)
        self.assertEqual(error.exception.code, "permission")

    def test_project_lock(self):
        project = Project.create(self.root / "demo")
        with locked(project):
            for attempt in (lambda: locked(project), lambda: host.locked_directory(project.root)):
                with self.assertRaises(EngineError) as error, attempt():
                    self.fail("second holder")
                self.assertEqual(error.exception.code, "conflict")
        with locked(project):
            pass
        expose(project.root, write=True)
        with self.assertRaises(EngineError) as error, locked(project):
            self.fail("writable by others")
        self.assertEqual(error.exception.code, "permission")

    def test_lock_waits_and_dies_with_holder(self):
        code = (
            "import sys,time\nfrom pathlib import Path\n"
            "from slai_engine.utils.host import locked_directory\n"
            "with locked_directory(Path(sys.argv[1])):\n print('held',flush=True)\n time.sleep(60)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", code, str(self.root)], stdout=subprocess.PIPE
        ) as holder:
            self.assertEqual(holder.stdout.readline().strip(), b"held")
            with self.assertRaises(EngineError), host.locked_directory(self.root):
                self.fail("lock is not shared between processes")
            victims = [holder, *psutil.Process(holder.pid).children()]
            timer = threading.Timer(0.3, lambda: [v.kill() for v in victims])
            timer.start()
            started = time.monotonic()
            with host.locked_directory(self.root, wait=True):
                self.assertGreater(time.monotonic() - started, 0.2)
            timer.join()

    def test_transfer_file(self):
        fd = host.transfer_file(self.root)
        try:
            data = os.urandom(3 << 20)
            self.assertEqual(host.write_at(fd, data, 5), len(data))
            self.assertEqual(host.read_at(fd, len(data), 5), data)
            self.assertEqual(host.read_at(fd, 9, len(data)), data[-5:])
            for path in self.root.iterdir():
                with self.assertRaises(PermissionError):
                    path.open("rb")
        finally:
            os.close(fd)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_foreign_connection_is_not_parent(self):
        import socket

        a, b = socket.socketpair()
        with a, b:
            self.assertFalse(host.peer_is_parent(a))

    def test_worker_dies_with_owner(self):
        """A crashed editor must not leave its governed worker behind."""
        if os.name != "nt":
            self.skipTest("Linux worker detects the closed channel instead")
        code = (
            "import os,sys,time\nfrom pathlib import Path\nfrom slai_engine.utils import host\n"
            "root=Path(sys.argv[1])\nfd=host.transfer_file(root)\n"
            "c=host.Child(Path(sys.executable),'timeit',['-n1','-r1','import time;time.sleep(60)'],"
            "cwd=root,env=host.worker_environment(root),transfer=fd)\n"
            "print(c.process.pid,flush=True)\ntime.sleep(60)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", code, str(self.root)], stdout=subprocess.PIPE
        ) as owner:
            worker = psutil.Process(int(owner.stdout.readline()))
            for process in psutil.Process(owner.pid).children():
                if process.pid != worker.pid:
                    process.kill()
            owner.kill()
            worker.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
