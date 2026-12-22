"""One immutable derivative per build key, with independent native worlds."""

import json
from dataclasses import dataclass
from types import MappingProxyType
from uuid import UUID, uuid4

import numpy as np

from .. import _native as native
from ..domain.contracts.asset import DocumentInfo, Index
from ..utils.engine_errors import EngineError
from ..geometry.tessellation import euler
from .compiler import decode, key


@dataclass(frozen=True)
class Asset:
    info: DocumentInfo
    index: Index
    textures: MappingProxyType
    meshes: MappingProxyType
    dependencies: MappingProxyType
    buffers: MappingProxyType

    def instantiate(self, offsets=((0.0, 0.0, 0.0),)):
        """Stage a whole world. Only a successful build escapes to the caller."""
        if (
            not offsets
            or len(offsets) * (len(self.meshes) + len(self.info.objects)) 
            > native.SLOT_BUDGET
        ):
            raise EngineError("capability")
        world = native.Runtime(native.Config())
        ids = {}
        surfaces = {s.id: s for s in self.index.surfaces}
        for offset in offsets:
            if len(offset) != 3:
                raise EngineError("validation")
            instance = uuid4()
            pending = list(self.info.objects)
            while pending:
                ready = [
                    o
                    for o in pending
                    if o.parent is None or (instance, o.parent) in ids
                ]
                if not ready:
                    raise EngineError("asset")
                edits = []
                for obj in ready:
                    s = surfaces[obj.id]
                    entity = native.Entity()
                    entity.object = str(obj.id)
                    entity.source = str(self.info.document)
                    entity.asset = self.index.key
                    entity.instance = f"{instance}/{obj.id}"
                    entity.material = str(obj.material or "")
                    frame = np.reshape(s.frame, (4, 4))
                    if obj.parent:
                        entity.parent = ids[instance, obj.parent]
                        frame = (
                            np.linalg.inv(np.reshape(surfaces[obj.parent].frame, (4, 4)))
                            @ frame
                        )
                    entity.position = frame[:3, 3] + (0 if obj.parent else offset)
                    entity.rotation = euler(frame[:3, :3])
                    if obj.id in self.meshes:
                        entity.mesh = self.meshes[obj.id]
                    edits.append(native.Edit(None, entity))
                    pending.remove(obj)
                handles = world.apply(world.snapshot().stamp, edits)
                ids.update({(instance, o.id): h for o, h in zip(ready, handles)})
            proxies = []
            for oid in self.meshes:
                lo, hi = np.array(surfaces[oid].bounds)
                proxy = native.Entity()
                proxy.parent = ids[instance, oid]
                proxy.instance = f"{instance}/{oid}/aabb"
                proxy.shape = "box"
                proxy.position = (lo + hi) / 2
                proxy.size = np.maximum(0.001, (hi - lo) / 2)
                proxies.append(native.Edit(None, proxy))
            if proxies:
                world.apply(world.snapshot().stamp, proxies)
        return world, MappingProxyType(ids)


def register(info, blob, segments, commit):
    index, images, buffers = decode(blob, info, key(info, segments, commit))
    meshes = {}
    deps = {index.key: tuple(o.id for o in info.objects)}
    for obj, s in zip(info.objects, index.surfaces):
        deps[obj.id] = (obj.material,) if obj.material else ()
        if obj.id in buffers:
            meshes[obj.id] = native.StaticMesh(*buffers[obj.id], s.material_json)
        if obj.material:
            deps[obj.material] = tuple(
                UUID(t["image"])
                for t in json.loads(s.material_json)["textures"].values()
            )
    deps.update({t.id: (t.sha256,) for t in index.textures})
    return Asset(
        info,
        index,
        MappingProxyType(images),
        MappingProxyType(meshes),
        MappingProxyType(deps),
        MappingProxyType(buffers),
    )
