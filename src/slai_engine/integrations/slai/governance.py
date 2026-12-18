"""Trusted deployment inputs. Project files cannot choose a key or interpreter."""

import os
import sys
from pathlib import Path

from ...utils.engine_errors import EngineError
from ...utils.engine_helpers import regular_input


def environment(state: Path, key: Path | None):
    if sys.platform != "linux":
        raise EngineError("version")
    if not state.is_absolute() or state.resolve() != state:
        raise EngineError("permission")
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = state.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise EngineError("permission")
    env = {
        "PATH": os.defpath,
        "HOME": str(state),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    if key is not None:
        if not key.is_absolute() or key.resolve() != key:
            raise EngineError("authority")
        with regular_input(key, limit=4096) as (stream, info):
            if (
                info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or info.st_nlink != 1
                or len(stream.read().strip()) < 32
            ):
                raise EngineError("authority")
        env["SLAI_GOVERNANCE_MASTER_KEY_FILE"] = str(key)
    return env
