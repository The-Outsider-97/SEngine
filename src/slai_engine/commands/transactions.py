"""Semantic inverses use values from the verified pre-edit checkpoint."""

from ..domain.contracts.asset import Rename, Transform
from ..utils.engine_errors import EngineError


def inverse(info, changes):
    objects = {o.id: o for o in info.objects}
    undo = []
    for cmd in changes:
        obj = objects.get(cmd.id)
        if obj is None:
            raise EngineError("reference")
        if isinstance(cmd, Rename):
            undo.append(Rename(op="rename", id=obj.id, value=obj.name))
        elif isinstance(cmd, Transform):
            undo.append(Transform(op="transform", id=obj.id, value=obj.local))
        else:
            raise EngineError("permission")
    return tuple(reversed(undo))
