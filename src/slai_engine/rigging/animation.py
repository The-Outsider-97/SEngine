"""Native playback of an SGEO rig. Lengths are metres, angles radians."""

from uuid import UUID

import numpy as np

from .. import _native as native
from ..domain.contracts.rig import Clip, Rig
from ..domain.contracts.world import metres


def _vector(value, scale=1.0):
    return tuple(v * scale for v in value) + (0.0,) * (4 - len(value))


def _track(track, nodes, prismatic, unit):
    out = native.Track()
    out.node = nodes[track.object]
    out.property = getattr(native.Property, track.property)
    out.blend = getattr(native.Blend, track.interpolation)
    if track.axis:
        out.axis = track.axis
    length = track.property == "translation" or (
        track.property == "joint" and track.object in prismatic
    )
    scale = unit if length else 1.0
    zero = (0.0,)
    out.keys = [
        native.Key(
            key.time,
            _vector(key.value, scale),
            _vector(key.incoming or zero, scale),
            _vector(key.outgoing or zero, scale),
        )
        for key in track.keys
    ]
    if track.span is not None:
        out.start, out.speed, out.span = track.start, track.speed, track.span
        out.repeat = track.repeat
        out.playback = getattr(native.Playback, track.playback)
    return out


class Player:
    """Evaluates one clip of a document. Stateless, so scrubbing equals playing."""

    def __init__(self, info, rig: Rig | None = None, clip: Clip | None = None, locals=None):
        unit = metres(1, info.unit)
        rig = rig or info.rig or Rig()
        self.order = tuple(o.id for o in info.objects)
        self.nodes = {oid: i for i, oid in enumerate(self.order)}
        self.unit = unit
        self.clip = clip
        self.duration = clip.duration if clip else 0.0
        nodes = []
        for obj in info.objects:
            local = np.reshape((locals or {}).get(obj.id, obj.local), (4, 4)).copy()
            local[:3, 3] *= unit
            nodes.append(
                native.Node(self.nodes[obj.parent] if obj.parent else -1, tuple(local.flat))
            )
        prismatic = {j.object for j in rig.joints if j.kind == "prismatic"}
        self.scale = {j.object: unit if j.object in prismatic else 1.0 for j in rig.joints}
        self.joints = {j.object: i for i, j in enumerate(rig.joints)}
        joints = [
            native.Joint(
                self.nodes[j.object],
                getattr(native.JointKind, j.kind),
                j.axis,
                *(v * self.scale[j.object] for v in (j.lower, j.upper, j.value)),
            )
            for j in rig.joints
        ]
        tracks = [_track(t, self.nodes, prismatic, unit) for t in (clip.tracks if clip else ())]
        self.rig = native.Rig(nodes, joints, tracks)

    def evaluate(self, time, overrides=None):
        """World matrices (n, 4, 4), visibility and joint values in document units."""
        values = {
            self.nodes[oid]: value * self.scale[oid] for oid, value in (overrides or {}).items()
        }
        world, visible, joints = self.rig.evaluate(float(time), values)
        return (
            world.reshape(-1, 4, 4),
            visible,
            {oid: joints[i] / self.scale[oid] for oid, i in self.joints.items()},
        )


def clip_of(rig: Rig | None, identity: UUID | None = None):
    """The requested clip, or the one that SGEO itself plays."""
    if rig is None:
        return None
    wanted = identity or rig.active
    return next((c for c in rig.clips if c.id == wanted), None)
