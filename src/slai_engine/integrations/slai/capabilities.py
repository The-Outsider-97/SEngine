from importlib.metadata import version

from ...api.contracts.requests import Hello
from ...api.contracts.responses import fingerprint


def identity(lock):
    return Hello(
        op="hello",
        schema_hash=fingerprint(),
        commit=lock.commit,
        version=version("sengine"),
        sgeo=lock.native_sgeo_format,
    )
