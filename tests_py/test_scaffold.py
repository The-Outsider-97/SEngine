"""Verify the actual foundation, not unimplemented runtime behavior."""

import importlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ScaffoldTests(unittest.TestCase):
    def test_namespace_imports(self):
        for name in (
            "slai_engine",
            "slai_engine.editor",
            "slai_engine.editor.workspaces.scene",
            "slai_engine.api",
            "slai_engine.domain",
            "slai_engine.utils",
            "slai_engine.projects",
            "slai_engine.integrations.slai",
            "slai_engine_worker",
        ):
            with self.subTest(package=name):
                self.assertIsNotNone(importlib.import_module(name))

    def test_upstream_pin(self):
        lock = json.loads((ROOT / "configs/slai.lock.json").read_text(encoding="utf-8"))
        self.assertRegex(lock["commit"], r"^[0-9a-f]{40}$")
        self.assertTrue(lock["branch"])
        self.assertTrue(lock["native_sgeo_format"])

    def test_required_paths(self):
        for name in (
            "app", "api", "configs", "core", "domain", "library",
            "utils", "src", "docs", ".github", "tests_py", "tests_c", "tests",
        ):
            with self.subTest(directory=name):
                self.assertTrue((ROOT / name).is_dir())
