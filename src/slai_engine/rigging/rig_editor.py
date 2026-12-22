"""Rig and clip edits as pure functions. Each returns new validated contracts."""

from uuid import uuid4

import numpy as np

from ..domain.contracts.rig import WIDTH, Clip, Joint, Keyframe, Rig, Track
from ..utils.engine_errors import EngineError

GRID = 1e-6  # keys closer than this are the same key


def _checked(model, source, /, **changes):
    """model_copy skips validation, so rebuild instead."""
    try:
        return model.model_validate({**{n: getattr(source, n) for n in model.model_fields}, **changes})
    except ValueError as exc:
        raise EngineError("validation") from exc


def joint_of(rig, oid):
    return next((j for j in rig.joints if j.object == oid), None) if rig else None


def set_joint(rig, joint):
    others = [j for j in rig.joints if j.object != joint.object]
    at = next((i for i, j in enumerate(rig.joints) if j.object == joint.object), len(others))
    return _checked(Rig, rig, joints=(*others[:at], joint, *others[at:]))


def change_joint(rig, oid, **changes):
    """Update one joint. The value stays inside new limits."""
    joint = joint_of(rig, oid)
    lower, upper = (changes.get(n, getattr(joint, n)) for n in ("lower", "upper"))
    if lower > upper:
        raise EngineError("validation")
    changes["value"] = float(np.clip(changes.get("value", joint.value), lower, upper))
    if changes.get("kind", joint.kind) != joint.kind:
        # Radians and lengths do not convert, so a new kind starts with its own range.
        reach = {"fixed": 0.0, "revolute": np.pi, "prismatic": 1.0}[changes["kind"]]
        changes.update(lower=-float(reach), upper=float(reach), value=0.0)
        rig = _without_tracks(rig, oid)
    keys = [
        k.value[0]
        for c in rig.clips
        for t in c.tracks
        if (t.object, t.property) == (oid, "joint")
        for k in t.keys
    ]
    if keys and not (changes.get("lower", joint.lower) <= min(keys) and max(keys) <= changes.get("upper", joint.upper)):
        raise EngineError("validation", reason="joint_keys")
    return set_joint(rig, _checked(Joint, joint, **changes))


def add_joint(rig, oid):
    return set_joint(rig, Joint(object=oid, kind="revolute", lower=-float(np.pi), upper=float(np.pi)))


def remove_joint(rig, oid):
    rig = _without_tracks(rig, oid)
    return _checked(Rig, rig, joints=tuple(j for j in rig.joints if j.object != oid))


def _without_tracks(rig, oid):
    clips = tuple(
        _checked(Clip, c, tracks=tuple(t for t in c.tracks if (t.object, t.property) != (oid, "joint")))
        for c in rig.clips
    )
    return _checked(Rig, rig, clips=clips)


# ---- Clips ----


def set_clip(rig, clip):
    clips = tuple(clip if c.id == clip.id else c for c in rig.clips)
    return _checked(Rig, rig, clips=clips if clip in clips else (*clips, clip))


def new_clip(rig, name="Clip", duration=4.0):
    taken = {c.name for c in rig.clips}
    label, n = name, 2
    while label in taken:
        label, n = f"{name} {n}", n + 1
    clip = Clip(id=uuid4(), name=label, duration=duration, tracks=())
    return _checked(Rig, rig, clips=(*rig.clips, clip), active=rig.active or clip.id), clip.id


def remove_clip(rig, identity):
    clips = tuple(c for c in rig.clips if c.id != identity)
    active = rig.active if rig.active != identity else (clips[0].id if clips else None)
    return _checked(Rig, rig, clips=clips, active=active)


def activate(rig, identity):
    return _checked(Rig, rig, active=identity)


def change_clip(rig, identity, **changes):
    clip = next(c for c in rig.clips if c.id == identity)
    return set_clip(rig, _checked(Clip, clip, **changes))


# ---- Keys ----


def to_clip(track, time):
    """Clip time of a stored key time."""
    return track.start + time / track.speed if track.span is not None else time


def to_track(track, time):
    return (time - track.start) * track.speed if track.span is not None else time


def sample(track, time):
    """The value of the track itself at a stored key time."""
    times = np.array([k.time for k in track.keys])
    values = np.array([k.value for k in track.keys], float)
    if time <= times[0]:
        return tuple(map(float, values[0]))
    if time >= times[-1]:
        return tuple(map(float, values[-1]))
    i = int(np.searchsorted(times, time, "right")) - 1
    a, b, h = values[i], values[i + 1], times[i + 1] - times[i]
    u = (time - times[i]) / h
    if track.interpolation == "step":
        out = a
    elif track.interpolation == "cubic":
        m, n = np.array(track.keys[i].outgoing) * h, np.array(track.keys[i + 1].incoming) * h
        out = (
            (2 * u**3 - 3 * u**2 + 1) * a + (u**3 - 2 * u**2 + u) * m
            + (3 * u**2 - 2 * u**3) * b + (u**3 - u**2) * n
        )
    elif track.interpolation == "slerp":
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        if a @ b < 0:
            b = -b
        angle = np.arccos(np.clip(a @ b, -1, 1))
        out = a if angle < 1e-9 else (np.sin((1 - u) * angle) * a + np.sin(u * angle) * b) / np.sin(angle)
    else:
        out = a + (b - a) * u
    return tuple(map(float, out))


def _slope(track, time):
    e = 1e-4
    a, b = (np.array(sample(track, t)) for t in (time - e, time + e))
    return tuple(map(float, (b - a) / (2 * e)))


def put_key(clip, index, time, value=None):
    """Insert or replace the key at a clip time. Without a value the motion is unchanged."""
    track = clip.tracks[index]
    limit = track.span if track.span is not None else clip.duration
    at = round(to_track(track, time), 6)
    if not 0 <= at <= limit:
        raise EngineError("validation")
    old = next((k for k in track.keys if abs(k.time - at) < GRID), None)
    slope = {}
    if track.interpolation == "cubic":
        tangent = _slope(track, at)
        slope = dict(
            incoming=old.incoming if old else tangent, outgoing=old.outgoing if old else tangent
        )
    key = Keyframe(time=old.time if old else at, value=tuple(value or sample(track, at)), **slope)
    keys = sorted([k for k in track.keys if k is not old] + [key], key=lambda k: k.time)
    return _track(clip, index, keys=tuple(keys))


def _track(clip, index, **changes):
    tracks = list(clip.tracks)
    tracks[index] = _checked(Track, tracks[index], **changes)
    return _checked(Clip, clip, tracks=tuple(tracks))


def move_keys(clip, chosen, delta):
    """Shift keys {(track, key)} in clip seconds. Keys that they land on are replaced."""
    if not chosen:
        return clip
    for index in {t for t, _ in chosen}:
        track = clip.tracks[index]
        limit = track.span if track.span is not None else clip.duration
        rate = track.speed if track.span is not None else 1.0
        moving = [k for i, k in enumerate(track.keys) if (index, i) in chosen]
        shift = delta * rate
        moved = [
            _checked(Keyframe, k, time=float(np.clip(round(k.time + shift, 6), 0, limit)))
            for k in moving
        ]
        times = [k.time for k in moved]
        if len(set(times)) != len(times):
            raise EngineError("conflict")
        still = [
            k for k in track.keys if k not in moving and all(abs(k.time - t) >= GRID for t in times)
        ]
        clip = _track(clip, index, keys=tuple(sorted(still + moved, key=lambda k: k.time)))
    return clip


def allowed_shift(clip, chosen, delta):
    """The part of a shift that keeps every chosen key inside its clip."""
    lo, hi = -np.inf, np.inf
    for index, i in chosen:
        track = clip.tracks[index]
        at = to_clip(track, track.keys[i].time)
        first, last = to_clip(track, 0.0), clip.duration
        if track.span is not None:
            last = to_clip(track, track.span)
        lo, hi = max(lo, first - at), min(hi, last - at)
    return float(np.clip(delta, lo, hi)) if chosen else 0.0


def remove_keys(clip, chosen):
    """Delete keys. A track without keys disappears."""
    tracks = []
    for index, track in enumerate(clip.tracks):
        keys = tuple(k for i, k in enumerate(track.keys) if (index, i) not in chosen)
        if keys:
            tracks.append(_checked(Track, track, keys=keys))
    return _checked(Clip, clip, tracks=tuple(tracks))


def set_interpolation(clip, index, kind):
    track = clip.tracks[index]
    if (kind == "slerp") != (track.property == "rotation_quaternion") and kind != "step":
        raise EngineError("validation")
    keys = []
    for k in track.keys:
        slope = (None, None)
        if kind == "cubic":
            zero = (0.0,) * WIDTH.get(track.property, 1)
            slope = (k.incoming or zero, k.outgoing or zero)
        keys.append(_checked(Keyframe, k, incoming=slope[0], outgoing=slope[1]))
    return _track(clip, index, interpolation=kind, keys=tuple(keys))


def add_track(clip, oid, value, time=0.0):
    """Start animating a joint with one key."""
    track = Track(object=oid, property="joint", keys=(Keyframe(time=float(time), value=(float(value),)),))
    return _checked(Clip, clip, tracks=(*clip.tracks, track))


def joint_track(clip, oid):
    if clip is None:
        return None
    return next((i for i, t in enumerate(clip.tracks) if (t.object, t.property) == (oid, "joint")), None)


def pose_joint(rig, clip, oid, time, value):
    """Set a joint where the operator sees it: on the clip when it is animated, else at rest."""
    index = joint_track(clip, oid)
    if index is None:
        return change_joint(rig, oid, value=float(value))
    return set_clip(rig, put_key(clip, index, time, (float(value),)))
