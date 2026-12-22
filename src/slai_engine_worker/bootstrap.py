"""Private subprocess entry. Never import SLAI from a project or launch directory."""

import logging
import subprocess
import sys
from pathlib import Path

from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.host import adopt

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
                timeout=20,  # a cold disk needs several seconds for the whole checkout
                text=True,
            ).strip()
        except subprocess.TimeoutExpired as exc:
            raise EngineError("timeout") from exc
        except subprocess.SubprocessError as exc:
            raise EngineError("version") from exc

    if (
        Path(git("rev-parse", "--show-toplevel")) != root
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
    if sys.argv[4] not in ("read", "edit", "lab", "train"):
        raise SystemExit(2)
    # Causes of the last session, inside the private state folder. The wire carries codes only.
    handler = logging.FileHandler(Path.cwd() / "worker.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger = logging.getLogger("sengine")
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    connection, storage = adopt(sys.argv[1], sys.argv[2])
    with connection as channel:
        serve(
            channel,
            lambda hello: verify(Path(sys.argv[3]), hello),
            storage,
            sys.argv[4],
        )
