"""The editable model that SPADRA Modeller keeps inside an SGEO file.

Modeller opens its own model and rewrites the ordinary SGEO objects from it. An edit of those objects
here would therefore vanish without a word at the next save there. So SEngine shows such a document
and edits only an independent copy, which records where it came from and what it no longer holds.
Nothing here solves, evaluates or rewrites the model.
"""

import base64
import binascii
import json
import zlib
from hashlib import sha256
from uuid import UUID

from slai_engine.domain.contracts.asset import Authoring, Origin

MODEL, INFO, ORIGIN = "modeller:model", "modeller:info", "sengine:origin"
SCHEMA, VERSION = "modeller.model.v1", 1
LIMIT = 60 << 20  # Modeller's own limit for the unpacked model
# What the ordinary SGEO objects carry as well, or what says nothing about the shape.
SHOWN = frozenset({"schema", "id", "name", "unit", "revision", "seq", "tolerance", "objects", "view", "provenance",
                   "legacy_face_names"})
OWN = ("sengine:", "slai.animation")


def _unpack(blob):
    """The stored model, or None when any check fails that Modeller makes when it opens the file."""
    try:
        if blob["encoding"] != "zlib+base64" or type(blob["schema_version"]) is not int:
            return None
        stream = zlib.decompressobj()
        raw = stream.decompress(base64.b64decode("".join(blob["chunks"]).encode("ascii"), validate=True), LIMIT + 1)
        if len(raw) > LIMIT or not stream.eof or len(raw) != blob["bytes"] or sha256(raw).hexdigest() != blob["sha256"]:
            return None
        model = json.loads(raw)
        return model if type(model) is dict else None
    except (KeyError, TypeError, ValueError, binascii.Error, zlib.error, RecursionError):
        return None


def read(doc, record):
    """Who owns the shape of this document, or None when nobody else does. `record` is its `as_dict()`."""
    metadata = doc.metadata
    if MODEL not in metadata:
        return None
    blob = metadata[MODEL]
    model = _unpack(blob)
    state, holds, revision, digest = "damaged", ("model",), None, None
    if model is not None:
        known = model.get("schema") == SCHEMA and blob["schema_version"] == VERSION
        state, digest = "intact" if known else "unknown", blob["sha256"]
        holds = tuple(sorted(k[:64] for k, v in model.items() if k not in SHOWN and v not in (None, {}, [], "", False)))[:32]
        objects = model.get("objects")
        rows = [o for o in objects.values() if type(o) is dict] if type(objects) is dict else []
        extra = {"visibility"} if any(o.get("visible") is False for o in rows) else set()
        extra |= {"links"} if any(o.get("meta") for o in rows) else set()  # which drawing a shape came from
        holds = tuple(sorted({*holds[:30], *extra}))
        found = model.get("revision")
        revision = found if type(found) is int and 0 <= found < 1 << 53 else None
    changed = any(k.startswith(OWN) for k in metadata) or any(
        k.startswith(OWN) for o in record["objects"] for k in (o.get("metadata") or {})
    ) or any(not {"modeller:object", "modeller:body"} & set(o.get("metadata") or {}) for o in record["objects"])
    return Authoring(app="SPADRA Modeller", state=state, model=digest, revision=revision, unit=doc.unit,
                     holds=holds, changed=changed)


def origin(doc):
    value = doc.metadata.get(ORIGIN)
    return None if value is None else Origin.model_validate_json(json.dumps(value))


def origin_of(doc, data_hash, authoring):
    """What an independent copy of this document says about its source."""
    return Origin(document=UUID(doc.document_id), revision=doc.revision, sha256=data_hash, source=authoring)


def detach(doc, found):
    """Take the editable model out and leave `found`, the record of where it is. The shown objects stay as they are."""
    metadata = {k: v for k, v in doc.metadata.items() if k not in (MODEL, INFO)}
    metadata[ORIGIN] = found.model_dump(mode="json")
    revision = doc.revision
    doc.set_metadata(metadata, replace=True)
    doc.model.revision = revision
    doc.model.validate()
    return doc
