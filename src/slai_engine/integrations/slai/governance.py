"""Trusted deployment inputs. Project files cannot choose a key or interpreter."""

import sys
from pathlib import Path

from ...utils import host
from ...utils.engine_errors import EngineError
from ...utils.engine_helpers import regular_input


def environment(state: Path, key: Path | None):
    if sys.platform not in ("linux", "win32"):
        raise EngineError("version")
    if not state.is_absolute() or state.resolve() != state:
        raise EngineError("permission")
    host.private_directory(state, parents=True, exist_ok=True)
    if not host.protected(state, state.stat()):
        raise EngineError("permission")
    env = {
        **host.worker_environment(state),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    if key is not None:
        if not key.is_absolute() or key.resolve() != key:
            raise EngineError("authority")
        with regular_input(key, limit=4096) as (stream, info):
            if (
                not host.protected(key, info)
                or info.st_nlink != 1
                or len(stream.read().strip()) < 32
            ):
                raise EngineError("authority")
        env["SLAI_GOVERNANCE_MASTER_KEY_FILE"] = str(key)
    return env
