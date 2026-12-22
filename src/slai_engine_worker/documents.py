"""Only the verified worker imports the upstream facade."""

import os
from time import perf_counter_ns
from uuid import UUID

from slai_engine.api.contracts.responses import DocumentResult
from slai_engine.api.transport.client import remaining
from slai_engine.domain.contracts.asset import Changes, DocumentInfo, Material, ObjectInfo
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest
from slai_engine.utils.host import write_at

from slai_engine.assets import cache, compiler

from . import animation, editing
from .artifact_bridge import source_bytes

REQUESTED = {
    "sgeo.edit": {"batch"},
    "sgeo.evaluate": {"time"},
    "sgeo.copy": {"name"},
}


def inspect_document(doc, data):
    if len(doc) > 256 or len(doc.materials()) > 128 or len(doc.images()) > 64:
        raise EngineError("capability")
    report = doc.validate("strict", max_issues=32, raise_on_error=True)
    exclusions = set()
    spec = doc.animation()
    if spec is not None:
        exclusions |= animation.exclusions(spec)
    if doc.modifiers():
        exclusions.add("modifier graph")
    if doc.unit not in ("m", "cm", "mm"):
        exclusions.add("units")
    if any("normal" in m.get("textures", {}) for m in doc.materials()):
        exclusions.add("normal maps require tangents")

    def optional(value):
        return UUID(value) if value else None

    objects = []
    for oid in doc.query_ids():
        obj = doc.get(oid)
        kind = (obj["geometry"] or {}).get("kind", "group")
        if kind not in {
            "group",
            "box",
            "mesh",
            "cylinder",
            "sphere",
            "nurbs_surface",
            "brep",
        }:
            exclusions.add(kind)
        if len(doc.ancestors(oid)) > 31:
            exclusions.add("hierarchy depth")
        objects.append(
            ObjectInfo(
                id=UUID(oid),
                parent=optional(obj["parent"]),
                name=obj["name"],
                family=optional(obj.get("family_id")),
                material=optional(obj.get("material")),
                kind=kind,
                local=tuple(map(float, obj["transform"])),
                component=editing.component(obj),
                source=editing.source(obj),
            )
        )
    return DocumentInfo(
        document=UUID(doc.document_id),
        revision=doc.revision,
        sha256=digest(data),
        version=doc.source_version,
        requires=tuple(doc.manifest()["requires"]),
        unit=doc.unit,
        objects=tuple(objects),
        materials=tuple(
            Material(
                id=UUID(m["id"]),
                name=m["name"],
                base_color=tuple(map(float, m["base_color"])),
                metallic=float(m["metallic"]),
                roughness=float(m["roughness"]),
                emissive=tuple(map(float, m["emissive"])),
                textures=tuple(sorted(m.get("textures", {}))),
            )
            for m in (doc.get_material(k["id"], resolved=True) for k in doc.materials())
        ),
        bounds=doc.bounds(),
        diagnostics=tuple(i.code for i in report.issues),
        animation=tuple(sorted(spec or {})),
        exclusions=tuple(sorted(exclusions)),
        name=doc.name,
        rig=animation.read(doc),
    )


def evaluate(doc, time):
    """SLAI's own pose at a time, as the reference for native playback."""
    pose = doc.evaluate(time)
    return canonical_bytes(
        {
            oid: {"world": list(map(float, pose.world_transform(oid))), "visible": pose.visible(oid)}
            for oid in doc.query_ids()
        }
    )


def process(msg, fd, editable, commit, verified):
    from src.utils.sgeo import SGEODocument
    from src.utils.spatial_formats.adapters.spatial_format_runtime import (
        build_spatial_adapter,
    )

    body = msg.body
    edit = body.op == "sgeo.edit"
    writes = edit or body.op == "sgeo.copy"
    given = {k for k in ("batch", "time", "name") if getattr(body, k) is not None}
    if (
        given != REQUESTED.get(body.op, set())
        or body.other is not None
        and not edit
        or writes
        and not editable
    ):
        raise EngineError("permission")
    start = perf_counter_ns()
    data, other, batch = source_bytes(msg, fd)
    ref = body.artifact.reference

    def response(info, validated, compiled=b"", hit=False):
        remaining(msg.deadline_ns)
        raw = info.model_dump_json().encode()
        if len(raw) > 4 << 20:
            raise EngineError("capability")
        os.ftruncate(fd, 0)
        offset = 0
        for part in (data, raw, compiled):
            if write_at(fd, part, offset) != len(part):
                raise EngineError("transport")
            offset += len(part)
        return DocumentResult(
            op=body.op,
            source_hash=info.sha256,
            info_size=len(raw),
            info_hash=digest(raw),
            source_size=len(data),
            compiled_size=len(compiled),
            compiled_hash=digest(compiled),
            hit=hit,
            validation_ns=validated - start,
            compilation_ns=perf_counter_ns() - validated,
        )

    prior = verified.get(ref.sha256)
    if (
        body.op == "sgeo.compile"
        and prior
        and (prior.document, prior.revision) == (ref.artifact_id, ref.revision)
    ):
        validated = perf_counter_ns()
        cached = cache.lookup(
            prior, compiler.key(prior, body.segments, commit), msg.scope.project
        )
        if cached is not None:
            return response(prior, validated, cached, True)

    def load(data, mode="read"):
        return SGEODocument.from_bytes(data, mode=mode, max_unpacked=32 << 20)

    with load(data, "write" if writes else "read") as doc:
        info = inspect_document(doc, data)
        if body.op not in ("sgeo.inspect", "sgeo.copy") and (
            info.document,
            info.revision,
        ) != (ref.artifact_id, ref.revision):
            raise EngineError("conflict")
        if body.op == "sgeo.evaluate":
            return response(info, perf_counter_ns(), evaluate(doc, body.time))
        if writes:
            if edit:
                doc = editing.apply(
                    doc,
                    Changes.validate_json(batch),
                    load(other) if other is not None else None,
                )
                expected = ref.revision + 1
            else:
                doc = doc.copy(fresh_id=True, name=body.name)
                expected = 1
            doc.validate(raise_on_error=True)
            data = doc.dumps()
            if len(data) > 16 << 20:
                raise EngineError("asset")
            with load(data) as saved:
                if (
                    saved.as_dict() != doc.as_dict()
                    or saved.revision != expected
                ):
                    raise EngineError("conflict")
                info = inspect_document(saved, data)
        validated = perf_counter_ns()
        compiled = b""
        hit = False
        if body.op in ("sgeo.compile", "sgeo.edit"):
            if info.exclusions:
                raise EngineError("capability")
            identity = compiler.key(info, body.segments, commit)
            if not edit and not prior:
                cached = cache.lookup(info, identity, msg.scope.project)
                if cached is not None:
                    verified.clear()
                    verified[info.sha256] = info
                    return response(info, validated, cached, True)
            adapter = build_spatial_adapter(doc.model, sha256=info.sha256)
            if adapter.reference["revision"] != info.revision or adapter.reference[
                "document_id"
            ] != str(info.document):
                raise EngineError("conflict")
            remaining(msg.deadline_ns)
            if edit:
                compiled = compiler.compile_asset(doc, info, body.segments, identity)
            else:
                compiled = cache.build(
                    doc, info, body.segments, identity, msg.scope.project
                )
                verified.clear()
                verified[info.sha256] = info
    return response(info, validated, compiled, hit)


def dispatch(msg, fd, editable, commit, verified):
    from src.utils.spatial_formats.common.errors import SpatialFormatError

    try:
        return process(msg, fd, editable, commit, verified)
    except (
        SpatialFormatError,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        raise EngineError("asset") from exc
