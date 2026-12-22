"""Package the qualified upstream modules directly, without installing SLAI's src."""

import hashlib
import os
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

# LF-normalized SHA-256 at configs/slai.lock.json. Never fetch code during build.
MODULES = {
    "applications/tools/__init__.py": "7f3a7a84d633556ebaef686db70f1a1104d753645364ac16061484cbf6213712",
    "applications/tools/errors.py": "fee7693f98526a4bd0c46413e613e26d0484fbda991fedf6014327e8d1000750",
    "applications/tools/storage.py": "2bf6b384932760cc955166c1efcffe04cec42979fe053599f146fb2af9aeacd0",
    "logs/logger.py": "cb8fda9e9345d0bb9895c45ca3ddaaa6781508bd6b4043f2ad2484358b1fec43",
    "logs/standards.py": "c044557d9b6a73d76b61d4fe8a22fc8ee7294116e10819fc513fb1a2ec764903",
    "src/utils/configuration.py": "80be51da0e41df12587d6be598e1dcc3f24899e8926cd552085108b1da10c443",
}


class QualifiedBuild(build_py):
    def run(self):
        super().run()
        root = Path(os.environ.get("SLAI_ROOT", Path(__file__).resolve().parents[2]))
        for source, expected in MODULES.items():
            path = root / source
            if not path.is_file():
                raise RuntimeError(
                    f"Set SLAI_ROOT to the pinned checkout. Missing {source}"
                )
            data = path.read_text(encoding="utf-8").encode("utf-8")
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError(
                    f"Unqualified SLAI module {source} {hashlib.sha256(data).hexdigest()} {expected}. Check configs/slai.lock.json"
                )
            target = source
            if source.startswith("src/"):
                target = "slai_engine/_configuration.py"
            elif source.startswith("logs/"):
                target = "slai_engine/_logging/" + source.rpartition("/")[2]
            output = Path(self.build_lib) / target
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)


from setuptools import Extension
from setuptools.command.build_ext import build_ext
import subprocess
import sys


class NativeBuild(build_ext):
    def build_extension(self, ext):
        import pybind11

        build = Path(self.build_temp).resolve()
        target = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        subprocess.run(
            [
                "cmake",
                "-S",
                ".",
                "-B",
                str(build),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_TESTING=OFF",
                "-DSENGINE_PYTHON=ON",
                f"-DPython_EXECUTABLE={sys.executable}",
                f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
                f"-DEXTENSION_DIR={target}",
            ],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build),
                "--config",
                "Release",
                "--target",
                "_native",
                "-j2",
            ],
            check=True,
        )


setup(
    ext_modules=[Extension("slai_engine._native", sources=[])],
    cmdclass={"build_py": QualifiedBuild, "build_ext": NativeBuild},
)
