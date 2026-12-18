"""Run against the installed package, including from an unrelated directory."""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from applications.tools.errors import AppError, Forbidden, DependencyMissing
from slai_engine.domain.contracts.asset import ArtifactRef
from slai_engine.settings import Lock, load_settings
from slai_engine.utils import config_loader as loader
from slai_engine.utils.engine_errors import EngineError, classify
from slai_engine.utils.engine_helpers import (
    MAX_BYTES, atomic_write, canonical_bytes, digest, parse, project_path,
)


class Foundation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.user = self.root / "host.yaml"
        self.project = self.root / "sengine.yaml"
        self.addCleanup(loader.clear_config_cache)

    def write(self, text, path=None):
        (path or self.user).write_text("schema_version: 1\n" + text, encoding="utf-8")

    def test_defaults(self):
        settings = load_settings(environ={})
        self.assertEqual(settings.engine.units, "m")
        self.assertTrue(settings.assets.is_absolute())
        with self.assertRaises(ValueError):
            settings.security.max_workers = 8

    def test_facade(self):
        self.write("engine: {units: cm}")
        values = loader.load_global_config(self.user)
        values["engine"].clear()
        self.assertEqual(loader.get_config_section("engine", config_path=self.user), {"units": "cm"})
        self.assertTrue(loader.get_config_cache_info()["has_data"])
        before = self.user.stat()
        self.write("engine: {units: mm}")
        os.utime(self.user, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(loader.load_global_config(self.user, cache_ttl=0)["engine"]["units"], "mm")
        self.assertEqual(loader.reload_config(self.user)["engine"]["units"], "mm")
        loader.clear_config_cache()
        self.assertFalse(loader.get_config_cache_info()["has_data"])
        with self.assertRaises(EngineError):
            loader.load_global_config(self.user, cache_ttl=float("nan"))

    def test_precedence(self):
        self.write("simulation: {step_seconds: 0.1}\nengine: {log_level: ERROR, units: cm}")
        self.write("simulation: {step_seconds: 0.2}\nengine: {units: mm}", self.project)
        kwargs = dict(user=self.user, project=self.root, environ={})
        self.assertEqual(load_settings(**kwargs).simulation.step_seconds, 0.2)
        kwargs["environ"] = {"SENGINE_LOG_LEVEL": "WARNING", "SENGINE_STEP_SECONDS": "0.3"}
        self.assertEqual(load_settings(**kwargs).simulation.step_seconds, 0.3)
        result = load_settings(**kwargs, step_seconds="0.4", log_level="DEBUG")
        self.assertEqual((result.simulation.step_seconds, result.engine.log_level, result.engine.units),
                         (0.4, "DEBUG", "mm"))

    def test_policy(self):
        for text in ("security: {max_workers: 64}", "training: {workers: 8}",
                     "engine: {cache_root: other}", "physics: {backend: jolt}"):
            self.write(text, self.project)
            with self.assertRaises(EngineError) as caught:
                load_settings(project=self.root, environ={})
            self.assertEqual(caught.exception.code, "permission")

    def test_validation(self):
        for text in ("engine: {units: ft}", "engine: {unknown: true}", "security: {max_workers: true}",
                     "training: {workers: 5}", "training: {enabled: 1}", "engine: {cache_root: recovery/x}",
                     "simulation: {step_seconds: 0}", "simulation: {step_seconds: '0.1'}",
                     "security: {timeout_seconds: .inf}", "simulation: {step_seconds: .nan}",
                     "training: {enabled: yes}", "rendering: {backend: fake}", "extra: {}"):
            with self.subTest(text=text), self.assertRaises(EngineError) as caught:
                self.write(text)
                load_settings(user=self.user, environ={})
            self.assertEqual(caught.exception.code, "configuration")

    def test_versions(self):
        for version in ("true", "1.0", "2", "'1'"):
            self.user.write_text("schema_version: " + version)
            with self.assertRaises(EngineError):
                load_settings(user=self.user, environ={})
        lock = load_settings(environ={}).lock.model_dump()
        with self.assertRaises(ValueError):
            Lock.model_validate({**lock, "commit": "a" * 40})

    def test_limits(self):
        for raw in (b"a: 1\na: 2", b"a: {x: 1, x: 2}", b"a: &x 1\nb: *x", b"a: !!str 2",
                    b"!!python/object/apply:os.system ['false']", b"a: !!binary AA==", b"[]",
                    b"a: " + b"[" * 30 + b"]" * 30, b"\xff", b"true: 2", b"a: .NaN"):
            with self.subTest(raw=raw), self.assertRaises(EngineError):
                parse(raw)
        self.user.write_bytes(b" " * (MAX_BYTES + 1))
        with self.assertRaises(EngineError):
            loader.load_global_config(self.user)

    def test_json(self):
        for raw in (b'{"x":1,"x":2}', b'{"a":NaN}', b'{"a":1e999}', b'{"a":0,}',
                    b'{"x":' * 40 + b'1' + b'}' * 40):
            with self.assertRaises(EngineError):
                parse(raw, json_only=True)

    def test_paths(self):
        for value in ("..", "/tmp", "a/../b", "C:foo", "a\\..\\b", "CON", "a:b", "."):
            with self.assertRaises(EngineError):
                project_path(self.root, value)
        self.assertEqual(project_path(self.root, "a\\b"), self.root / "a" / "b")

    def test_symlink(self):
        try:
            (self.root / "link").symlink_to(self.root.parent, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaises(EngineError):
            project_path(self.root, "link/escape")
        self.write("engine: {units: mm}")
        self.project.symlink_to(self.user)
        with self.assertRaises(EngineError):
            load_settings(project=self.root, environ={})

    def test_mapping(self):
        cid = uuid4()
        for source, code, retry in [(TimeoutError(), "timeout", True), (KeyboardInterrupt(), "cancel", False),
                                    (OSError(errno.EBUSY, "secret"), "conflict", True),
                                    (PermissionError(errno.EACCES, "secret"), "permission", False),
                                    (Forbidden("secret"), "permission", False),
                                    (DependencyMissing("secret"), "dependency", False),
                                    (ValueError("secret"), "internal", False)]:
            err = classify(source, "write", cid)
            self.assertIsInstance(err, AppError)
            self.assertIs(err.__cause__, source)
            self.assertEqual(err.code, code)
            envelope = json.dumps(err.envelope())
            self.assertNotIn("secret", envelope)
            self.assertEqual(json.loads(envelope)["error"]["details"],
                             dict(operation="write", retryable=retry, correlation_id=str(cid),
                                  severity=err.details["severity"]))

    def test_interruption(self):
        self.user.write_bytes(b"prior")
        for cause in (KeyboardInterrupt(), OSError(errno.ENOSPC, "full")):
            with patch("os.replace", side_effect=cause), self.assertRaises((KeyboardInterrupt, EngineError)):
                atomic_write(self.user, b"next")
            self.assertEqual(self.user.read_bytes(), b"prior")
            self.assertEqual(list(self.root.iterdir()), [self.user])

    def test_concurrent(self):
        contents = [bytes([i]) * 4096 for i in range(12)]
        def publish(data):
            atomic_write(self.user, data)
            return self.user.read_bytes()
        with ThreadPoolExecutor(4) as pool:
            for data in pool.map(publish, contents):
                self.assertIn(data, contents)

    def test_digest(self):
        self.assertEqual(digest(canonical_bytes({"x": 1, "b": 2})), digest(b'{"b":2,"x":1}'))
        with self.assertRaises(ValueError):
            canonical_bytes({"a": float("inf")})
        a, b = [load_settings(environ={}, log_level=l).receipt()["artifact"] for l in ("INFO", "DEBUG")]
        self.assertEqual(a["artifact_id"], b["artifact_id"])
        self.assertNotEqual(a["sha256"], b["sha256"])
        self.assertEqual(ArtifactRef.model_validate_json(json.dumps(a)).revision, 1)

    def run_cli(self, *args):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SENGINE_")}
        return subprocess.run([sys.executable, "-m", "slai_engine", "validate", *args],
                              env=env, cwd=self.root, capture_output=True, text=True)

    def test_cli(self):
        out = self.run_cli("--report", self.user)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), json.loads(self.user.read_text()))
        for args in [("--unknown", "secret"), ("--step-seconds", "nan"), ("--log-level", "secret")]:
            out = self.run_cli(*args)
            self.assertEqual(out.returncode, 2)
            self.assertFalse(json.loads(out.stderr)["ok"])
            self.assertNotIn("secret", out.stderr)
        self.write("physics: {backend: jolt}")
        out = self.run_cli("--user", self.user)
        self.assertEqual(out.returncode, 3)
        self.assertEqual(json.loads(out.stderr)["error"]["code"], "capability")

    def test_isolation(self):
        subprocess.run([sys.executable, "-c", """
import sys
from slai_engine.settings import load_settings
load_settings(environ={})
assert not {'src','PySide6','PyQt5','slai_engine.editor','slai_engine_worker','slai_engine.native'} & sys.modules.keys()
"""], cwd=self.root, check=True)

    def test_environment(self):
        for env in ({"SENGINE_WORKERS": "1"}, {"SENGINE_STEP_SECONDS": "Infinity"},
                    {"SENGINE_STEP_SECONDS": "-1"}, {"SENGINE_LOG_LEVEL": "secret"}):
            with self.assertRaises(EngineError) as failure:
                load_settings(environ=env, log_level="INFO", step_seconds="0.5")
            self.assertNotIn("secret", json.dumps(failure.exception.envelope()))

    def test_ambiguous_numbers(self):
        for value in ("012", "0x0C", "1_2", "1:01"):
            self.write("security: {max_workers: " + value + "}")
            with self.assertRaises(EngineError):
                load_settings(user=self.user, environ={})

    def test_failed_flush(self):
        self.user.write_bytes(b"prior")
        with patch("os.fsync", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(EngineError):
            atomic_write(self.user, b"next")
        self.assertEqual(self.user.read_bytes(), b"prior")
        self.assertEqual(list(self.root.iterdir()), [self.user])

    def test_concurrent_cache(self):
        self.write("engine: {units: cm}")
        def read(_):
            data = loader.load_global_config(self.user)
            return data["engine"].pop("units")
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(read, range(50))), ["cm"] * 50)

    def test_cli_storage(self):
        out = self.run_cli("--report", self.root / "missing" / "report.json")
        self.assertEqual(out.returncode, 4)
        self.assertEqual(json.loads(out.stderr)["error"]["details"]["operation"], "write")
