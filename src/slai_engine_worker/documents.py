"""Only the verified worker imports the upstream facade."""

import os
from time import perf_counter_ns
from uuid import UUID

from slai_engine.api.contracts.responses import DocumentResult
from slai_engine.api.transport.client import remaining
from slai_engine.domain.contracts.asset import DocumentInfo, ObjectInfo
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest
from slai_engine.utils.host import write_at

from slai_engine.assets import cache, compiler

from .artifact_bridge import source_bytes


def inspect_document(doc, data):
    if len(doc) > 64 or len(doc.materials()) > 128 or len(doc.images()) > 64:
        raise EngineError("capability")
    report = doc.validate("strict", max_issues=32, raise_on_error=True)
    exclusions = set()
    animation = doc.animation()
    if animation is not None:
        exclusions.add("animation")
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
                local=tuple(obj["transform"]),
            )
        )
    if not any(o.kind != "group" for o in objects):
        exclusions.add("no surface")
    info = DocumentInfo(
        document=UUID(doc.document_id),
        revision=doc.revision,
        sha256=digest(data),
        version=doc.source_version,
        requires=tuple(doc.manifest()["requires"]),
        unit=doc.unit,
        objects=tuple(objects),
        materials=tuple(UUID(m["id"]) for m in doc.materials()),
        bounds=doc.bounds(),
        diagnostics=tuple(i.code for i in report.issues),
        animation=tuple(sorted(animation or {})),
        exclusions=tuple(sorted(exclusions)),
    )
    if len(canonical_bytes(info.model_dump(mode="json"))) > 58000:
        raise EngineError("capability")
    return info


def process(msg, fd, editable, commit, verified):
    from src.utils.sgeo import SGEODocument
    from src.utils.spatial_formats.adapters.spatial_format_runtime import (
        build_spatial_adapter,
    )

    body = msg.body
    edit = body.op == "sgeo.edit"
    if bool(body.changes) != edit or edit and not editable:
        raise EngineError("permission")
    start = perf_counter_ns()
    data = source_bytes(msg, fd)
    ref = body.artifact.reference

    def response(info, validated, compiled=b"", hit=False):
        remaining(msg.deadline_ns)
        os.ftruncate(fd, 0)
        if write_at(fd, data, 0) != len(data) or write_at(
            fd, compiled, len(data)
        ) != len(compiled):
            raise EngineError("transport")
        return DocumentResult(
            op=body.op,
            info=info,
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

    with load(data, "write" if edit else "read") as doc:
        info = inspect_document(doc, data)
        if body.op != "sgeo.inspect" and (info.document, info.revision) != (
            ref.artifact_id,
            ref.revision,
        ):
            raise EngineError("conflict")
        if edit:
            doc.apply(
                [c.model_dump(mode="json") for c in body.changes],
                expected_revision=ref.revision,
            )
            doc.validate(raise_on_error=True)
            data = doc.dumps()
            if len(data) > 16 << 20:
                raise EngineError("asset")
            with load(data) as saved:
                if (
                    saved.as_dict() != doc.as_dict()
                    or saved.revision != ref.revision + 1
                ):
                    raise EngineError("conflict")
                info = inspect_document(saved, data)
        validated = perf_counter_ns()
        compiled = b""
        hit = False
        if body.op != "sgeo.inspect":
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
