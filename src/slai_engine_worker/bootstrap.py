"""Private subprocess entry. Never import SLAI from a project or launch directory."""

import os
import socket
import subprocess
import sys
from pathlib import Path

from slai_engine.utils.engine_errors import EngineError

from slai_engine.integrations.slai.capabilities import identity
from slai_engine.settings import load_settings

from .transport import serve


def verify(root, hello):
    lock = load_settings(environ={}).lock
    if hello != identity(lock) or not root.is_absolute() or root != root.resolve():
        raise EngineError("version")

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(root), *args],
                timeout=5,
                text=True,
            ).strip()
        except subprocess.SubprocessError as exc:
            raise EngineError("version") from exc

    if (
        git("rev-parse", "--show-toplevel") != str(root)
        or git("rev-parse", "HEAD") != lock.commit
        or git("remote", "get-url", "origin").removesuffix(".git") != lock.repository
    ):
        raise EngineError("version")
    paths = ["src", "checkpointing", "logs", "applications/tools"]
    git("diff", "--quiet", "--no-ext-diff", "HEAD", "--", *paths)
    for name in git("ls-files", "--others", "-z", "--", *paths).split("\0"):
        if name and "__pycache__" not in Path(name).parts:
            raise EngineError("version")
    # Do not consume untracked bytecode from the checkout.
    sys.pycache_prefix = str(Path.cwd() / "bytecode")
    sys.path.insert(0, str(root))
    from src.utils import sgeo

    if (
        sgeo.FORMAT_VERSION != hello.sgeo
        or sgeo.SCHEMA != "slai.sgeo/0.3"
        or not all(
            callable(getattr(sgeo, key, None))
            for key in ("open_document", "validate", "inspect")
        )
    ):
        raise EngineError("version")


if __name__ == "__main__":
    os.umask(0o077)
    os.set_inheritable(int(sys.argv[3]), False)
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        serve(
            channel,
            lambda hello: verify(Path(sys.argv[2]), hello),
            int(sys.argv[3]),
            sys.argv[4] == "edit",
        )
