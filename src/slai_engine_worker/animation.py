"""Translate between engine rigs and SGEO v1/v2 animation without losing meaning.

SGEO clips are nameless and bind one object. The engine groups them into named clips
through the document metadata key below. Only the active clip has SGEO instances, so
SLAI's own evaluator always reproduces what the engine plays.
"""

from uuid import UUID, uuid5

from slai_engine.domain.contracts.rig import Clip, Joint, Keyframe, Rig, Track

CLIPS = "sengine:clips"
SUPPORTED = {"duration", "tracks", "joints", "clips", "instances"}
CHANNELS = {
    "translation",
    "rotation_angle",
    "rotation_quaternion",
    "scale",
    "visibility",
    "joint",
}
WINDOW = ("start", "speed", "span", "repeat", "playback")


def exclusions(spec):
    """Names of features that the native evaluator cannot reproduce."""
    found = {"animation " + k for k in set(spec) - SUPPORTED if spec[k]}
    tracks = list(spec["tracks"])
    for clip in spec.get("clips", []):
        tracks += clip["tracks"]
    if any(t["property"] not in CHANNELS for t in tracks):
        found.add("animated family parameters")
    return found


def _channel(value):
    if isinstance(value, bool):
        return (float(value),)
    return tuple(map(float, value)) if isinstance(value, (list, tuple)) else (float(value),)


def _track(record, oid, **window):
    cubic = record.get("interpolation") == "cubic"
    default = "step" if record["property"] == "visibility" else "linear"
    return Track(
        object=UUID(oid),
        property=record["property"],
        interpolation=record.get("interpolation", default),
        axis=tuple(map(float, record["axis"])) if "axis" in record else None,
        keys=tuple(
            Keyframe(
                time=float(k["time"]),
                value=_channel(k["value"]),
                incoming=_channel(k["in_tangent"]) if cubic else None,
                outgoing=_channel(k["out_tangent"]) if cubic else None,
            )
            for k in record["keyframes"]
        ),
        **window,
    )


def _windowed(clip, member):
    window = dict(
        start=float(member["start"]),
        speed=float(member.get("speed", 1)),
        span=float(clip["duration"]),
        repeat=member.get("repeat", 1),
        playback=member.get("playback", "once"),
    )
    return [_track(t, member["object_id"], **window) for t in clip["tracks"]]


def read(doc):
    spec = doc.animation()
    if spec is None:
        return None
    joints = tuple(
        Joint(
            object=UUID(j["object_id"]),
            kind=j["kind"],
            **(
                {}
                if j["kind"] == "fixed"
                else dict(
                    axis=tuple(map(float, j["axis"])),
                    lower=float(j["lower"]),
                    upper=float(j["upper"]),
                    value=float(j.get("value", 0)),
                )
            ),
        )
        for j in spec.get("joints", [])
    )
    if exclusions(spec):
        return Rig(joints=joints)
    library = {c["id"]: c for c in spec.get("clips", [])}
    table = doc.metadata.get(CLIPS)
    if table is not None and not spec["tracks"]:
        try:
            live = {(i["clip_id"], i["object_id"], i["start"]) for i in spec.get("instances", [])}
            named = []
            expected = set()
            for entry in table["clips"]:
                tracks = []
                for member in entry["members"]:
                    tracks += _windowed(library[member["clip_id"]], member)
                    if entry["id"] == table["active"]:
                        expected.add((member["clip_id"], member["object_id"], member["start"]))
                named.append(
                    Clip(id=UUID(entry["id"]), name=entry["name"], duration=float(entry["duration"]),
                         tracks=tuple(tracks))
                )
            if live == expected:
                return Rig(joints=joints, clips=tuple(named),
                           active=UUID(table["active"]) if table["active"] else None)
        except (KeyError, TypeError, ValueError, AttributeError):
            pass  # Another tool changed the animation. Show what the file really plays.
    tracks = [_track(t, t["object_id"]) for t in spec["tracks"]]
    for instance in spec.get("instances", []):
        tracks += _windowed(library[instance["clip_id"]], instance)
    if not tracks:
        return Rig(joints=joints)
    clip = Clip(
        id=uuid5(UUID(doc.document_id), "timeline"),
        name="Timeline",
        duration=float(spec["duration"]),
        tracks=tuple(tracks),
    )
    return Rig(joints=joints, clips=(clip,), active=clip.id)


def _keyframe(track, key):
    wide = track.property in ("translation", "scale", "rotation_quaternion")

    def raw(value):
        return list(value) if wide else bool(value[0]) if track.property == "visibility" else value[0]

    record = {"time": key.time, "value": raw(key.value)}
    if track.interpolation == "cubic":
        record.update(in_tangent=raw(key.incoming), out_tangent=raw(key.outgoing))
    return record


def specification(rig, document):
    """SGEO v2 animation and the clip name table. Identities derive from the content's place."""
    document = UUID(document)
    joints = []
    for j in rig.joints:
        record = {"id": str(uuid5(document, f"joint/{j.object}")), "object_id": str(j.object), "kind": j.kind}
        if j.kind != "fixed":
            record.update(axis=list(j.axis), lower=j.lower, upper=j.upper, value=j.value)
        joints.append(record)
    library, instances, table = [], [], []
    for clip in rig.clips:
        groups = {}
        for t in clip.tracks:
            span = clip.duration if t.span is None else t.span
            groups.setdefault((t.object, t.start, t.speed, span, t.repeat, t.playback), []).append(t)
        members = []
        for n, ((target, *window), tracks) in enumerate(groups.items()):
            values = dict(zip(WINDOW, window))
            cid = str(uuid5(clip.id, f"member/{n}"))
            records = []
            for t in tracks:
                record = {"property": t.property, "interpolation": t.interpolation,
                          "keyframes": [_keyframe(t, k) for k in t.keys]}
                if t.axis:
                    record["axis"] = list(t.axis)
                records.append(record)
            library.append({"id": cid, "duration": values.pop("span"), "tracks": records})
            member = {"clip_id": cid, "object_id": str(target), **values}
            members.append(member)
            if clip.id == rig.active:
                instances.append({"id": str(uuid5(clip.id, f"instance/{n}")), **member})
        table.append({"id": str(clip.id), "name": clip.name, "duration": clip.duration, "members": members})
    active = next((c for c in rig.clips if c.id == rig.active), None)
    return (
        {"duration": active.duration if active else 1.0, "tracks": [], "joints": joints,
         "clips": library, "instances": instances},
        {"active": str(rig.active) if rig.active else None, "clips": table},
    )


def without(rig, removed):
    """Drop joints and tracks whose object no longer exists."""
    if rig is None:
        return None
    return rig.model_copy(
        update=dict(
            joints=tuple(j for j in rig.joints if j.object not in removed),
            clips=tuple(
                c.model_copy(update={"tracks": tuple(t for t in c.tracks if t.object not in removed)})
                for c in rig.clips
            ),
        )
    )


def write(doc, rig):
    if rig is None or not rig.joints and not rig.clips:
        doc.set_animation(None)
        metadata = doc.metadata
        if metadata.pop(CLIPS, None) is not None:
            doc.set_metadata(metadata, replace=True)
        return
    spec, table = specification(rig, doc.document_id)
    doc.set_animation(spec, version=2)
    doc.set_metadata({CLIPS: table})
