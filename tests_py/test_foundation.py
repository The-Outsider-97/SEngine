"""Run against the installed package, including from an unrelated directory."""
from concurrent.futures import ThreadPoolExecutor
from asyncio import CancelledError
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
from slai_engine.utils import model_loader, temp_loader
from slai_engine.utils.engine_errors import EngineError, classify, diagnostic_source, POLICY, REASONS
from slai_engine.utils.host import settled
from slai_engine.utils.engine_helpers import (
    MAX_BYTES, atomic_write, canonical_bytes, digest, parse, project_path, regular_input, read_bytes,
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
        self.write("simulation: {step_seconds: 0.01}\nengine: {log_level: ERROR, units: cm}")
        self.write("simulation: {step_seconds: 0.02}\nengine: {units: mm}", self.project)
        kwargs = dict(user=self.user, project=self.root, environ={})
        self.assertEqual(load_settings(**kwargs).simulation.step_seconds, 0.02)
        kwargs["environ"] = {"SENGINE_LOG_LEVEL": "WARNING", "SENGINE_STEP_SECONDS": "0.03"}
        self.assertEqual(load_settings(**kwargs).simulation.step_seconds, 0.03)
        result = load_settings(**kwargs, step_seconds="0.04", log_level="DEBUG")
        self.assertEqual((result.simulation.step_seconds, result.engine.log_level, result.engine.units),
                         (0.04, "DEBUG", "mm"))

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
                     "simulation: {step_seconds: 0}", "simulation: {step_seconds: 0.06}", "physics: {backend: disabled}",
                     "training: {lanes: 0}", "training: {lanes: 49}", "simulation: {step_seconds: '0.1'}",
                     "security: {timeout_seconds: .inf}", "security: {start_seconds: 0}", "simulation: {step_seconds: .nan}",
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
            if os.name != "nt":
                raise
            import _winapi
            _winapi.CreateJunction(str(self.root.parent), str(self.root / "link"))
            with self.assertRaises(EngineError):
                project_path(self.root, "link/escape")
            with self.assertRaises(EngineError):
                read_bytes(self.root / "link" / self.root.name / "host.yaml")
            self.skipTest("junctions rejected, file symlinks need a Windows privilege: " + str(exc))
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
            details = json.loads(envelope)["error"]["details"]
            if isinstance(source, OSError) and source.errno in (errno.EBUSY, errno.EACCES):
                self.assertEqual(details.pop("reason"), "locked" if source.errno == errno.EBUSY else "permission_denied")
            self.assertEqual(details,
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
            # A plain Windows reader can lose the open race. It must never see torn data.
            return settled(self.user.read_bytes)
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
        for name, backend in (("physics", "jolt"), ("rendering", "bgfx")):
            self.write(f"{name}: {{backend: {backend}}}")
            out = self.run_cli("--user", self.user)
            self.assertEqual(out.returncode, 3)
            error = json.loads(out.stderr)["error"]
            self.assertEqual((error["code"], error["details"]["reason"]), ("capability", name + "_backend"))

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

    def test_cache_limit_and_lru(self):
        for i in range(loader.CACHE_LIMIT):
            path = self.root / str(i)
            self.write("engine: {units: cm}", path)
            loader.load_global_config(path)
        loader.load_global_config(self.root / "0")
        self.write("engine: {units: mm}")
        loader.load_global_config(self.user)
        loader.load_global_config(self.root / "0")
        info = loader.get_config_cache_info()
        self.assertEqual((info["entries"], info["hits"], info["evictions"]),
                         (loader.CACHE_LIMIT, 2, 1))
        self.assertEqual(len(loader._CONFIG_BINDING._known_paths), info["entries"])
        loader.clear_config_cache()
        self.assertEqual(loader.get_config_cache_info()["entries"], 0)

    def test_failed_load_discards_stale_snapshot(self):
        self.write("engine: {units: mm}")
        loader.load_global_config(self.user)
        self.user.write_text("invalid: [")
        with self.assertRaises(EngineError):
            loader.load_global_config(self.user)
        self.assertFalse(loader.get_config_cache_info()["has_data"])
        for i in range(80):
            with self.assertRaises(EngineError):
                loader.load_global_config(self.root / str(i))
        self.assertFalse(loader._CONFIG_BINDING._known_paths)

    def test_forced_reload_and_expiry(self):
        self.write("engine: {units: mm}")
        with patch.object(loader.time, "monotonic", side_effect=[1, 2, 5, 6, 7]):
            loader.load_global_config(self.user)
            loader.load_global_config(self.user, cache_ttl=2)
            loader.load_global_config(self.user, cache_ttl=2)
            loader.reload_config(self.user)
            info = loader.get_config_cache_info()
        self.assertEqual((info["hits"], info["misses"]), (1, 3))

    def test_parser_direct_limits(self):
        for raw in (b"x: " + b"a" * MAX_BYTES, b'{"\\ud800": 0}', b"key: \xff", None):
            with self.assertRaises(EngineError):
                parse(raw, json_only=raw is not None and raw.startswith(b"{"))

    def test_input_types(self):
        for path in (self.root, Path("relative.yaml")):
            with self.assertRaises(EngineError):
                read_bytes(path)
        (self.root / "ordinary").write_bytes(b"data")
        with self.assertRaises(EngineError):
            project_path(self.root, "ordinary/child")
        if hasattr(os, "mkfifo"):
            os.mkfifo(self.user)
            with self.assertRaises(EngineError):
                read_bytes(self.user)

    def test_changed_during_read(self):
        self.user.write_bytes(b"first")
        with self.assertRaises(EngineError) as caught:
            with regular_input(self.user) as (stream, _):
                self.assertEqual(stream.read(), b"first")
                self.user.write_bytes(b"second")
        self.assertEqual(caught.exception.code, "conflict")

    def test_error_boundary(self):
        for source, code in ((PermissionError(), "permission"), (ImportError(), "dependency"),
                             (CancelledError(), "cancel")):
            failure = classify(source, "secret-operation", "secret-id")
            self.assertEqual(failure.code, code)
            self.assertEqual(failure.operation, "runtime")
            self.assertNotIn("secret", json.dumps(failure.envelope()))
            failure.envelope()["error"]["details"].clear()
            self.assertEqual(failure.details["correlation_id"], failure.correlation_id)
            self.assertIs(classify(failure), failure)
        self.assertEqual(EngineError("unknown").code, "internal")

    def test_structured_templates(self):
        self.addCleanup(temp_loader.clear_template_cache)
        self.write("options: {unit: cm}")
        doc = temp_loader.load_template(self.user.name, root=self.root)
        self.assertNotIn("__config_path__", doc)
        doc["options"].clear()
        self.assertEqual(temp_loader.load_template(self.user.name, root=self.root)["options"], {"unit": "cm"})
        self.write("options: {unit: mm}")
        self.assertEqual(temp_loader.load_template(self.user.name, root=self.root)["options"], {"unit": "mm"})
        self.assertEqual(loader.get_config_cache_info()["entries"], 0)
        temp_loader.clear_template_cache()
        self.assertEqual(temp_loader._TEMPLATES.cache_info()["entries"], 0)

    def test_text_templates(self):
        text = "{{name}} is plain data"
        (self.root / "help.md").write_text(text)
        (self.root / "skip.py").write_text("raise AssertionError()")
        self.user.write_text("a: b")
        self.assertEqual(temp_loader.list_templates(root=self.root), ("help.md", "host.yaml"))
        self.assertEqual(temp_loader.load_template("help.md", root=self.root), text)
        self.assertEqual(temp_loader.load_template("host.yaml", root=self.root, structured=False), "a: b")
        for value in (b"", b"abc\0", b"\xff", b"x" * (MAX_BYTES + 1)):
            (self.root / "help.md").write_bytes(value)
            with self.assertRaises(EngineError):
                temp_loader.load_template("help.md", root=self.root)

    def test_invalid_templates(self):
        (self.root / "bad.json").write_text('{"k":1,"k":2}')
        self.user.write_text("a: !!python/object/apply:os.system ['false']")
        for name in ("bad.json", "host.yaml", "../host.yaml", "skip.py", "C:\\bad.txt"):
            with self.assertRaises(EngineError):
                temp_loader.load_template(name, root=self.root)

    def manifest(self, payload=b"model"):
        path = self.root / "manifest.json"
        (self.root / "weights.bin").write_bytes(payload)
        entry = {"path": "weights.bin", "size": len(payload), "sha256": digest(payload)}
        path.write_text(json.dumps({"schema_version": 1, "models": {"sample": entry}}))
        return path, entry

    def test_model_streaming(self):
        manifest, entry = self.manifest(b"x" * (1024**2 + 17))
        model, = model_loader.verify_models(manifest)
        self.assertEqual((model.name, model.sha256), ("sample", entry["sha256"]))
        self.assertNotIn("torch", sys.modules)

    def test_model_mismatch(self):
        manifest, _ = self.manifest()
        for data in (b"other", b"truncated", b""):
            (self.root / "weights.bin").write_bytes(data)
            with self.assertRaises(EngineError) as caught:
                model_loader.verify_models(manifest)
            self.assertEqual(caught.exception.code, "asset")

    def test_model_schema(self):
        path, item = self.manifest()
        for change in ({"size": True}, {"sha256": "abc"}, {"path": "../bad"}, {"path": "manifest.json"},
                       {"url": "invalid"}, {"size": model_loader.MAX_TOTAL_BYTES + 1}):
            path.write_text(json.dumps({"schema_version": 1, "models": {"sample": {**item, **change}}}))
            with self.assertRaises(EngineError):
                model_loader.load_manifest(path)
        for entries in ({}, {"a": item, "b": item}, {"bad name": item}):
            path.write_text(json.dumps({"schema_version": 1, "models": entries}))
            with self.assertRaises(EngineError):
                model_loader.load_manifest(path)

    def test_resources_reject_symlinks(self):
        path, item = self.manifest()
        try:
            self.user.symlink_to(self.root / "weights.bin")
        except OSError as exc:
            self.skipTest(str(exc))
        item["path"] = self.user.name
        path.write_text(json.dumps({"schema_version": 1, "models": {"id": item}}))
        with self.assertRaises(EngineError):
            model_loader.verify_models(path)
        with self.assertRaises(EngineError):
            temp_loader.load_template(self.user.name, root=self.root)
        with self.assertRaises(EngineError):
            atomic_write(self.user, b"wrong")
        self.assertEqual((self.root / "weights.bin").read_bytes(), b"model")

    def test_cli_resources(self):
        path, _ = self.manifest()
        self.write("engine: {units: mm}")
        args = ["--template", self.user, "--model-manifest", path]
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertEqual(receipt["models_verified"], 1)
        self.assertTrue(receipt["template_validated"])
        self.assertNotIn(str(self.root), result.stdout)
        target = self.root / "weights.bin"
        result = self.run_cli(*args, "--report", target)
        self.assertEqual(result.returncode, 4)
        self.assertEqual(target.read_bytes(), b"model")
        target.write_bytes(b"wrong")
        result = self.run_cli(*args, "--report", self.root / "receipt")
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.root / "receipt").exists())

    def test_report_protects_config(self):
        self.write("engine: {units: cm}")
        prior = self.user.read_bytes()
        out = self.run_cli("--user", self.user, "--report", self.user)
        self.assertEqual(out.returncode, 4)
        self.assertEqual(self.user.read_bytes(), prior)
        self.write("engine: {units: mm}", self.project)
        out = self.run_cli("--project", self.root, "--report", self.project)
        self.assertEqual(out.returncode, 4)
        self.assertIn("units: mm", self.project.read_text())

    def test_complete_wire_contract(self):
        for code, policy in POLICY.items():
            for reason in [None] + [r for r, spec in REASONS.items() if spec.code == code]:
                with self.subTest(code=code, reason=reason):
                    exc = EngineError(code, "parse", reason=reason, fields=("units",),
                                      source="project", location=(3, 5))
                    body = json.loads(canonical_bytes(exc.envelope()))
                    decoded = EngineError.from_envelope(body)
                    self.assertEqual(decoded.envelope(), body)
                    self.assertEqual(decoded.status, exc.status)
                    self.assertEqual(decoded.exit_code, policy.exit_code)
                    self.assertEqual(decoded.retryable, exc.retryable)

    def test_reject_invalid_wire_data(self):
        for key, value in (("retryable", 0), ("severity", "fatal"), ("reason", "changed"),
                           ("operation", "secret"), ("fields", ["secret"]), ("source", "secret"),
                           ("correlation_id", "not-an-id"), ("line", True)):
            raw = EngineError("validation").envelope()
            raw["error"]["details"][key] = value
            with self.assertRaises(EngineError) as caught:
                EngineError.from_envelope(raw)
            self.assertEqual(caught.exception.reason, "invalid_envelope")
            self.assertNotIn("secret", json.dumps(caught.exception.envelope()))
        for value in (None, {}, [], {"schema_version": True}, {"schema_version": 1, "ok": 0}):
            with self.assertRaises(EngineError):
                EngineError.from_envelope(value)

    def test_safe_boundary_ignores_mutable_upstream_context(self):
        err = EngineError("configuration", fields=["units", "secret"], reason="schema")
        err.details.update(password="secret", trace=object(), fields=["secret"])
        err.hint = err.message = "secret"
        self.assertNotIn("secret", json.dumps(err.envelope()))
        self.assertEqual(err.to_dict()["details"]["fields"], ["units"])
        self.assertEqual(err.to_dict(), err.envelope()["error"])

    def test_storage_actionability(self):
        for number, reason, status, retry in (
                (errno.ENOENT, "missing", 404, False), (errno.ENOSPC, "disk_full", 507, False),
                (errno.EBUSY, "locked", 423, True), (errno.EROFS, "read_only", 403, False),
                (errno.ENOTDIR, "not_directory", 400, False), (errno.EMFILE, "resource_busy", 503, True)):
            source = OSError(number, "secret", "/secret/location")
            err = classify(source, "write")
            self.assertEqual((err.reason, err.status, err.retryable), (reason, status, retry))
            self.assertIs(err.__cause__, source)
            self.assertNotIn("secret", json.dumps(err.envelope()))

    def test_upstream_and_database_mapping(self):
        import sqlite3
        from applications.tools.errors import StorageError
        for exc, reason in [(sqlite3.OperationalError("database is locked"), "locked"),
                            (StorageError("private detail", reason="disk_full"), "disk_full")]:
            error = classify(exc, "write")
            self.assertEqual(error.reason, reason)
            self.assertNotIn("private detail", json.dumps(error.envelope()))

    def test_diagnostic_source_isolation(self):
        def observe(source):
            with diagnostic_source(source):
                with diagnostic_source("report"):
                    self.assertEqual(EngineError("asset").details["source"], "report")
                return EngineError("asset").details["source"]
        sources = ["template", "project", "user", "model"] * 10
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(observe, sources)), sources)
        self.assertNotIn("source", EngineError("asset").details)

    def test_settings_diagnostic_layers(self):
        self.write("training: {workers: 7}")
        for kwargs, source, reason in (
                ({"user": self.user}, "user", "retired_workers"),
                ({"environ": {"SENGINE_LOG_LEVEL": "secret"}}, "environment", "schema"),
                ({"step_seconds": -1}, "cli", "schema")):
            with self.assertRaises(EngineError) as caught:
                load_settings(**{"environ": {}, **kwargs})
            details = caught.exception.to_dict()["details"]
            self.assertEqual((details["source"], details["reason"]), (source, reason))
            self.assertIn("fields", details)
            self.assertNotIn("secret", json.dumps(details))

    def test_yaml_and_json_locations(self):
        for raw, kind, line in ((b"x: 1\nx: secret", "duplicate", 2),
                                (b"x: &ref secret", "unsafe_yaml", 1),
                                (b'{"x": 1,\n}', "syntax", 2)):
            with self.assertRaises(EngineError) as caught:
                parse(raw, json_only=raw.startswith(b"{"))
            details = caught.exception.to_dict()["details"]
            self.assertEqual((details["reason"], details["line"]), (kind, line))
            self.assertGreaterEqual(details["column"], 1)
            self.assertNotIn("secret", json.dumps(caught.exception.envelope()))

    def test_parser_budgets(self):
        for raw, reason in ((b"x: " + b"9" * 300, "value"), (b"x: \xff", "encoding"),
                            (b" " * (MAX_BYTES + 1), "oversize"),
                            (json.dumps({str(i): i for i in range(4100)}).encode(), "complexity")):
            with self.assertRaises(EngineError) as caught:
                parse(raw, json_only=raw.startswith(b"{"))
            self.assertEqual(caught.exception.reason, reason)

    def test_canonical_json_domain(self):
        for value in ({1: "a"}, {True: 1}, {"a": (1, 2)}, {"a": {"b": float("inf")}},
                      {"a": "\ud800"}, {"a": 10**260}):
            with self.assertRaises(ValueError):
                canonical_bytes(value)
        cycle = []
        cycle.append(cycle)
        with self.assertRaises(EngineError):
            canonical_bytes(cycle)
        doc = {"z": [True, None, "€"], "a": 1}
        self.assertEqual(json.loads(canonical_bytes(doc)), doc)
        self.assertEqual(canonical_bytes(doc), canonical_bytes(dict(reversed(list(doc.items())))))

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_input_removed_while_open(self):
        self.user.write_bytes(b"old")
        with self.assertRaises(EngineError) as caught:
            with regular_input(self.user):
                self.user.unlink()
        self.assertEqual(caught.exception.reason, "changed")

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_parent_replaced_during_publish(self):
        folder = self.root / "output"
        folder.mkdir()
        target = folder / "result"
        target.write_bytes(b"old")
        real_sync = os.fsync

        def move_parent(fd):
            real_sync(fd)
            folder.rename(self.root / "moved")
            folder.mkdir()
            target.write_bytes(b"unrelated")

        with patch("os.fsync", side_effect=move_parent), self.assertRaises(EngineError) as caught:
            atomic_write(target, b"wrong")
        self.assertEqual(caught.exception.reason, "changed")
        self.assertEqual(target.read_bytes(), b"unrelated")
        self.assertEqual((self.root / "moved" / "result").read_bytes(), b"old")
        self.assertEqual(len(list((self.root / "moved").iterdir())), 1)

    @unittest.skipUnless(os.name == "posix", "POSIX directory sync")
    def test_directory_sync_failure_is_post_commit(self):
        import stat
        sync = os.fsync

        def sync_file_only(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno.EIO, "sync failure")
            sync(fd)

        self.user.write_bytes(b"old")
        with patch("os.fsync", side_effect=sync_file_only), self.assertRaises(EngineError) as caught:
            atomic_write(self.user, b"new")
        self.assertEqual(caught.exception.reason, "durability")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(self.user.read_bytes(), b"new")
        self.assertEqual(list(self.root.iterdir()), [self.user])

    def test_preserve_first_failure_on_cleanup_error(self):
        self.user.write_bytes(b"old")
        first = OSError(errno.ENOSPC, "primary")
        second = PermissionError("cleanup")
        with patch("os.replace", side_effect=first), patch("os.unlink", side_effect=second):
            with self.assertRaises(EngineError) as caught:
                atomic_write(self.user, b"new")
        self.assertIs(caught.exception.__cause__, first)
        self.assertIs(first.cleanup_error, second)
        self.assertEqual(self.user.read_bytes(), b"old")

    def test_report_protects_hard_link(self):
        self.user.write_bytes(b"old")
        self.project.hardlink_to(self.user)
        with self.assertRaises(EngineError) as caught:
            atomic_write(self.user, b"new", protected=[self.project])
        self.assertEqual(caught.exception.reason, "protected")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(self.user.read_bytes(), b"old")

    def test_model_integrity_reason(self):
        manifest, _ = self.manifest()
        for data, reason in ((b"other", "digest_mismatch"), (b"bad", "size_mismatch")):
            (self.root / "weights.bin").write_bytes(data)
            with self.assertRaises(EngineError) as caught:
                model_loader.verify_models(manifest)
            self.assertEqual(caught.exception.reason, reason)
            self.assertEqual(caught.exception.details["source"], "model")

    def test_cli_classified_error(self):
        self.write("engine: {units: cm, units: secret}")
        output = self.run_cli("--user", self.user)
        self.assertEqual(output.returncode, 2)
        self.assertEqual(output.stdout, "")
        self.assertNotIn("secret", output.stderr)
        decoded = EngineError.from_envelope(json.loads(output.stderr))
        self.assertEqual(decoded.reason, "duplicate")
        self.assertEqual(decoded.details["source"], "user")
        self.assertEqual(decoded.details["line"], 2)

    def test_incoming_diagnostic_keeps_original_scope(self):
        raw = EngineError("storage").envelope()
        with diagnostic_source("report"):
            self.assertEqual(EngineError.from_envelope(raw).envelope(), raw)
