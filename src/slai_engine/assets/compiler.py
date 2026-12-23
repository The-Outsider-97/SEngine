"""SEMA v2. Little endian, contiguous count-derived spans, no embedded paths."""

import json
from collections import OrderedDict
from struct import Struct
from uuid import UUID

import numpy as np

from ..domain.contracts.asset import Index, Surface, Texture
from ..geometry.tessellation import evaluate, matrix, normals, split
from ..utils.engine_helpers import canonical_bytes, digest

HEADER = Struct("<4sII")
LIMIT = 64 << 20


def key(info, segments, commit):
    # All dependencies are embedded in the verified container.
    return digest(
        canonical_bytes(
            [
                str(info.document),
                info.revision,
                info.sha256,
                commit,
                "SEMA2-frame-f64-rhZ-m-flat-aabb-mujoco3.3.7",
                segments,
                segments // 2,
            ]
        )
    )


class Reuse:
    """Surface buffers by their exact inputs, so an edit only recomputes what it changed.

    A key covers the whole geometry record, the part of the transform that is baked
    into the vertices, the unit and the resolution. The oldest entries leave first
    once the buffers pass `limit` bytes.
    """

    def __init__(self, limit=128 << 20):
        self.limit = limit
        self.entries = OrderedDict()
        self.size = self.hits = self.misses = 0

    def surface(self, doc, oid, geometry, linear, segments):
        raw = json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()
        name = digest(
            canonical_bytes([digest(raw), linear.tobytes().hex(), segments, doc.unit])
        )
        found = self.entries.get(name)
        if found is not None:
            self.hits += 1
            self.entries.move_to_end(name)
            return found
        self.misses += 1
        found = evaluate(doc, oid, linear, segments)
        size = sum(b.nbytes for b in found)
        if size <= self.limit:
            for buffer in found:
                buffer.setflags(write=False)
            self.entries[name] = found
            self.size += size
            while self.size > self.limit:
                _, old = self.entries.popitem(last=False)
                self.size -= sum(b.nbytes for b in old)
        return found


def compile_asset(doc, info, segments, identity, reuse=None):
    if info.exclusions:
        raise ValueError("unsupported source requirements")
    textures = []
    surfaces = []
    payload = bytearray()
    for image in doc.images():
        record = Texture(
            id=UUID(image["id"]),
            **{k: image[k] for k in ("size", "mime", "sha256", "width", "height")},
        )
        data = doc.image_bytes(image["id"])
        if digest(data) != record.sha256 or len(data) != record.size:
            raise ValueError("image mismatch")
        textures.append(record)
        payload.extend(data)
    model = doc.model
    worlds = model.world_transforms()
    geometry = {o["id"]: o["geometry"] for o in model.objects}
    reuse = Reuse() if reuse is None else reuse
    for obj in info.objects:
        oid = str(obj.id)
        world = matrix(worlds[oid], doc.unit)
        frame, linear = split(world)
        material = doc.material_of(oid) or {}
        material.pop("metadata", None)
        args = dict(
            id=obj.id,
            world_si=tuple(world.flat),
            frame=tuple(frame.flat),
            material_json=canonical_bytes(material).decode(),
        )
        if obj.kind == "group":
            surfaces.append(
                Surface(
                    **args,
                    vertices=0,
                    triangles=0,
                    uv=False,
                    bounds=None,
                    collision="none",
                    fidelity="group",
                )
            )
            continue
        v, f, n, uv = reuse.surface(doc, oid, geometry[oid], linear, segments)
        if material.get("textures") and not len(uv):
            raise ValueError("missing UV")
        lo, hi = v.min(0), v.max(0)
        if np.max(hi - lo) > 2000:
            raise ValueError("collider quota")
        surfaces.append(
            Surface(
                **args,
                vertices=len(v),
                triangles=len(f),
                uv=bool(len(uv)),
                bounds=(tuple(lo), tuple(hi)),
                collision="aabb",
                fidelity={"mesh": "indexed", "box": "planar-box"}.get(
                    obj.kind, "tessellated"
                ),
            )
        )
        for buf, fmt in zip((v, f, n, uv), ("<f8", "<u4", "<f8", "<f8")):
            if len(payload) + buf.nbytes > LIMIT:
                raise ValueError("asset quota")
            payload.extend(buf.astype(fmt, copy=False).tobytes())
    index = (
        Index(key=identity, textures=tuple(textures), surfaces=tuple(surfaces))
        .model_dump_json()
        .encode()
    )
    if len(index) > 2 << 20 or len(index) + len(payload) + HEADER.size > LIMIT:
        raise ValueError("index quota")
    return HEADER.pack(b"SEMA", 2, len(index)) + index + payload


def decode(blob, info, identity):
    if type(blob) != bytes or not HEADER.size <= len(blob) <= LIMIT:
        raise ValueError("asset length")
    magic, version, size = HEADER.unpack_from(blob)
    if magic != b"SEMA" or version != 2 or size > 2 << 20:
        raise ValueError("asset version")
    pos = HEADER.size

    def take(count):
        nonlocal pos
        start = pos
        pos += count
        if pos > len(blob):
            raise ValueError("truncated span")
        return memoryview(blob)[start:pos]

    index = Index.model_validate_json(bytes(take(size)))
    if index.key != identity or tuple(s.id for s in index.surfaces) != tuple(
        o.id for o in info.objects
    ):
        raise ValueError("wrong identity")
    images = {}
    for t in index.textures:
        raw = take(t.size)
        if t.id in images or digest(raw) != t.sha256:
            raise ValueError("bad texture")
        images[t.id] = raw
    buffers = {}

    def array(count, width, fmt="<f8"):
        data = take(count * width * np.dtype(fmt).itemsize)
        return np.frombuffer(data, dtype=fmt).reshape(count, width)

    for obj, s in zip(info.objects, index.surfaces):
        material = json.loads(s.material_json)
        if material.get("id") != (str(obj.material) if obj.material else None):
            raise ValueError("material identity")
        for slot, spec in material.get("textures", {}).items():
            if slot == "normal" or UUID(spec["image"]) not in images:
                raise ValueError("texture dependency")
        if obj.kind == "group":
            if (
                s.vertices
                or s.triangles
                or s.bounds
                or s.collision != "none"
                or s.fidelity != "group"
            ):
                raise ValueError("invalid group")
            continue
        v = array(s.vertices, 3)
        f = array(s.triangles, 3, "<u4")
        n = array(s.triangles, 3)
        uv = array(s.vertices if s.uv else 0, 2)
        if (
            s.collision != "aabb"
            or not np.isfinite(uv).all()
            or not np.allclose(n, normals(v, f), rtol=0, atol=1e-12)
            or not np.array_equal(s.bounds, [v.min(0), v.max(0)])
        ):
            raise ValueError("invalid surface")
        buffers[obj.id] = (v, f, n, uv)
    if pos != len(blob):
        raise ValueError("trailing bytes")
    return index, images, buffers
