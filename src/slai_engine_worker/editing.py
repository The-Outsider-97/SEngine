"""Apply one approved batch through the SGEO document API as a single revision."""

import json
from uuid import UUID, uuid5

from slai_engine.domain.contracts.asset import (
    Add,
    Animate,
    Assign,
    Component,
    Detach,
    Duplicate,
    EditMaterial,
    Merge,
    Remove,
    Rename,
    Reparent,
    Restore,
    SetComponent,
    Source,
    Transform,
)
from slai_engine.domain.contracts.rig import Rig
from slai_engine.domain.contracts.world import metres
from slai_engine.utils.engine_errors import EngineError

from . import animation, authoring

COMPONENT = "sengine:component"
SOURCE = "sengine:source"


def attribute(metadata, key, contract):
    value = metadata.get(key)
    return None if value is None else contract.model_validate_json(json.dumps(value))


def _metadata(now, oid, key, value):
    """The operation that changes one entry of an object's metadata, which is `now` this."""
    current = {k: v for k, v in now.items() if k != key}
    if value is not None:
        current[key] = value.model_dump(mode="json", exclude_none=True)
    return {"op": "metadata", "id": oid, "value": current}


def _add(doc, change):
    unit = 1 / metres(1, doc.unit)
    x, y, z = (v * unit for v in change.size)
    options = dict(
        name=change.name,
        parent=str(change.parent) if change.parent else None,
        object_id=str(change.id),
        transform=list(change.transform),
    )
    if change.material and change.shape != "group":
        options["material"] = str(change.material)
    if change.shape == "group":
        doc.add_group(**options)
    elif change.shape == "box":
        doc.add_box(size=(x, y, z), **options)
    elif change.shape == "sphere":
        doc.add_sphere(x / 2, **options)
    else:
        doc.add_cylinder(x / 2, z, **options)
    if change.component:
        oid = str(change.id)
        doc.apply([_metadata(doc.get(oid).get("metadata", {}), oid, COMPONENT, change.component)])


def _material(doc, value):
    fields = dict(
        name=value.name,
        base_color=list(value.base_color),
        metallic=value.metallic,
        roughness=value.roughness,
        emissive=list(value.emissive),
    )
    if any(m["id"] == str(value.id) for m in doc.materials()):
        doc.update_material(str(value.id), **fields)
    else:
        doc.add_material(material_id=str(value.id), **fields)


def _merge(doc, other, change, rig, other_hash):
    """Copy every object, material and image with new identities.

    A single root becomes the placed object itself. Several roots share a new group.
    """
    if other is None or other.modifiers():
        raise EngineError("capability")
    spec = other.animation()
    if spec is not None and animation.exclusions(spec):
        raise EngineError("capability")
    incoming = animation.read(other)
    # The host names the file. Only the document itself can say who owns its shape.
    owner = authoring.read(other, other.as_dict())
    taken = authoring.origin_of(other, other_hash, owner) if owner else authoring.origin(other)
    model = other.copy(fresh_id=True)
    before = metres(1, model.unit)
    model.convert_unit(doc.unit)
    scale = before / metres(1, doc.unit)
    from src.utils.spatial_formats.common.transforms import compose

    def new_id(old):
        return str(uuid5(change.id, old))

    root = str(change.id)
    origin = change.source.model_copy(update={"origin": taken}).model_dump(mode="json", exclude_none=taken is None)
    record = model.as_dict()
    roots = [o["id"] for o in record["objects"] if not o.get("parent")]
    operations = []
    if len(roots) != 1:
        operations.append({"op": "add", "id": root, "name": change.name,
                           "transform": list(change.transform), "metadata": {SOURCE: origin}})
    images, materials, families = {}, {}, {}
    for image in record["images"]:
        images[image["id"]] = new_id(image["id"])
        operations.append({"op": "add_image", "id": images[image["id"]], "name": image["name"],
                           "data": model.image_bytes(image["id"])})
    for material in record["materials"]:
        old = material["id"]
        materials[old] = new_id(old)
        value = dict(material, id=materials[old])
        value["textures"] = {
            slot: dict(spec, image=images[spec["image"]])
            for slot, spec in material.get("textures", {}).items()
        }
        operations.append({"op": "add_material", "value": value})
    for family in record["families"]:
        families[family["id"]] = new_id(family["id"])
        operations.append({"op": "add_family", "value": dict(family, id=families[family["id"]])})
    objects = {o["id"]: o for o in record["objects"]}
    names = {oid: new_id(oid) for oid in objects}
    if len(roots) == 1:
        names[roots[0]] = root
    ordered = []
    for oid in objects:
        chain = []
        while oid is not None and oid not in ordered and oid not in chain:
            chain.append(oid)
            oid = objects[oid].get("parent")
        ordered += reversed(chain)
    for oid in ordered:
        obj = objects[oid]
        if roots == [oid]:
            obj = dict(obj, name=change.name,
                       transform=list(compose(change.transform, obj["transform"])),
                       metadata={**(obj.get("metadata") or {}), SOURCE: origin})
        entry = {
            "id": names[oid],
            "name": obj["name"],
            "parent": names[obj["parent"]] if obj.get("parent") else root if len(roots) != 1 else None,
            "transform": obj["transform"],
            "metadata": obj.get("metadata") or {},
            "material": materials[obj["material"]] if obj.get("material") else None,
        }
        if "family_id" in obj:
            entry.update(op="instantiate", family_id=families[obj["family_id"]],
                         parameters=obj.get("parameters", {}), family_type=obj.get("family_type"))
        else:
            entry.update(op="add", geometry=obj.get("geometry"))
        operations.append(entry)
    for start in range(0, len(operations), 1000):
        doc.apply(operations[start : start + 1000])
    if incoming is None:
        return rig

    def moved(track):
        track = track.model_copy(update={"object": UUID(names[str(track.object)])})
        if track.property != "translation" or scale == 1:
            return track
        return track.model_copy(update={"keys": tuple(
            k.model_copy(update={f: tuple(x * scale for x in v) for f in ("value", "incoming", "outgoing")
                                 if (v := getattr(k, f)) is not None})
            for k in track.keys)})

    def scaled(joint):
        factor = scale if joint.kind == "prismatic" else 1
        return joint.model_copy(update=dict(object=UUID(names[str(joint.object)]), lower=joint.lower * factor,
                                            upper=joint.upper * factor, value=joint.value * factor))

    base = rig or Rig()
    clips = tuple(
        c.model_copy(update=dict(id=UUID(new_id(str(c.id))), tracks=tuple(map(moved, c.tracks)))) for c in incoming.clips
    )
    active = base.active
    if active is None and incoming.active:
        active = clips[[c.id for c in incoming.clips].index(incoming.active)].id
    return Rig.model_validate(dict(joints=base.joints + tuple(map(scaled, incoming.joints)),
                                   clips=base.clips + clips, active=active))


def restore(doc, other):
    """Keep the document identity and continue its revision history."""
    if other is None or other.document_id != doc.document_id:
        raise EngineError("conflict")
    result = other.copy(fresh_id=False)
    result.model.revision = doc.revision + 1
    result.model.validate()
    return result


def apply(doc, changes, other, source_hash, other_hash=None):
    """Return the edited document at exactly the next revision, or raise with nothing kept."""
    if any(isinstance(c, Restore) for c in changes):
        if len(changes) != 1:
            raise EngineError("permission")
        return restore(doc, other)
    revision = doc.revision
    owner = authoring.read(doc, doc.as_dict())
    if isinstance(changes[0], Detach):
        if owner is None:
            raise EngineError("conflict")
        authoring.detach(doc, authoring.origin_of(doc, source_hash, owner))
        changes = changes[1:]
    elif owner is not None:
        raise EngineError("permission", reason="authored_source")
    spec = doc.animation()
    structural = any(isinstance(c, (Animate, Merge, Remove)) for c in changes)
    if structural and spec is not None and animation.exclusions(spec):
        raise EngineError("capability")
    rig = animation.read(doc) if structural else None
    if structural and spec is not None:
        # SGEO refuses to remove animated objects, so detach the rig for the batch.
        animation.write(doc, None)
    simple, known = [], {}  # every call of `doc.apply` checks the whole document, so plain changes wait for each other
    for change in changes:
        if isinstance(change, (Rename, Transform)):
            simple.append(change.model_dump(mode="json"))
            continue
        if isinstance(change, SetComponent):
            oid = str(change.id)
            simple.append(_metadata(known.get(oid) or doc.get(oid).get("metadata", {}), oid, COMPONENT, change.value))
            known[oid] = simple[-1]["value"]
            continue
        if simple:
            doc.apply(simple)
            simple, known = [], {}
        if isinstance(change, Reparent):
            doc.reparent(str(change.id), str(change.value) if change.value else None, keep_world=True)
        elif isinstance(change, Remove):
            removed = doc.remove_tree(str(change.id))
            rig = animation.without(rig, {UUID(r) for r in removed})
        elif isinstance(change, Duplicate):
            doc.duplicate(str(change.id))
        elif isinstance(change, Add):
            _add(doc, change)
        elif isinstance(change, Assign):
            doc.set_material(str(change.id), str(change.value) if change.value else None)
        elif isinstance(change, EditMaterial):
            _material(doc, change.value)
        elif isinstance(change, Animate):
            rig = change.value
        elif isinstance(change, Merge):
            rig = _merge(doc, other, change, rig, other_hash)
        else:
            raise EngineError("permission")
    if simple:
        doc.apply(simple)
    if structural and (rig is not None or spec is not None):
        animation.write(doc, rig)
    doc.model.revision = revision + 1
    doc.model.validate()
    return doc


def component(obj):
    return attribute(obj.get("metadata", {}), COMPONENT, Component)


def source(obj):
    return attribute(obj.get("metadata", {}), SOURCE, Source)
