"""The free space around an object, from the bounding boxes of one compiled revision.

A box in world axes contains its object, so the gap between two boxes is never more than the real
gap: it proves that objects are apart, and never that they touch. Drawn meshes of round shapes lie
inside the shape, so their boxes get room for that. A free surface has no such bound, and the result
is then an estimate. SLAI's SpatialAgent measures the
distance between the points named here, and an accepted move is an ordinary edit with its undo.
"""

import math
from dataclasses import dataclass
from uuid import UUID

import numpy as np

BASIS = "bounding boxes in world axes"
SLACK = 1e-9  # metres, so that a rounded position still keeps the wanted clearance
STEPS = 64  # objects that one direction may have to pass
SEGMENTS = 32  # corners of a drawn circle, see `Document.segments`
ROUND = 2 * (1 - math.cos(math.pi / SEGMENTS))  # what a drawn round shape can lack, as a part of its half size


@dataclass(frozen=True)
class Clearance:
    """What is nearest to an object in one exact revision, and how to keep a wanted distance."""

    document: UUID
    revision: int
    sha256: str
    object: UUID
    other: UUID
    source: tuple  # the two points between which the agent measures, in metres
    target: tuple
    wanted: float  # m
    bound: bool  # whether both boxes are sure to contain their objects
    move: tuple | None  # m in world axes. None: enough room already, or no way out
    after: tuple | None = None  # the two nearest points once it moved
    distance: float | None = None  # m, measured by `agent`
    agent: str = ""
    unit: str = "m"
    basis: str = BASIS

    @property
    def confidence(self):
        """What the distance proves about the real surfaces."""
        return "unknown" if not self.distance else "apart" if self.bound else "estimate"

    def __str__(self):
        if self.distance:
            return f"{'at least' if self.bound else 'about'} {self.distance:.4g} m away"
        return "may touch: the bounding boxes meet"


def points(one, two):
    """The nearest points of two boxes. The same point where they meet."""
    low, high = np.maximum(one[0], two[0]), np.minimum(one[1], two[1])
    middle = (low + high) / 2
    return np.where(low <= high, middle, high_side(one, two)), np.where(low <= high, middle, high_side(two, one))


def high_side(one, two):
    """Per axis the face of `one` that looks at `two`."""
    return np.where(one[1] < two[0], one[1], one[0])


def gaps(box, others):
    """Distance from one box to each of the others."""
    return np.linalg.norm(np.maximum(0, np.maximum(others[:, 0] - box[1], box[0] - others[:, 1])), axis=1)


def escape(box, others, wanted):
    """The shortest move along one world axis that leaves `wanted` to every other box, or None."""
    best = None
    for axis in range(3):
        for way in (1, -1):
            shift = np.zeros(3)
            for _ in range(STEPS):
                near = gaps(box + shift, others) < wanted
                if not near.any():
                    if best is None or abs(shift[axis]) < np.abs(best).max():
                        best = shift
                    break
                if way > 0:
                    shift[axis] = others[near, 1, axis].max() + wanted + SLACK - box[0, axis]
                else:
                    shift[axis] = others[near, 0, axis].min() - wanted - SLACK - box[1, axis]
    return best


def surrounding(asset):
    """{object: (lowest corner, highest corner, whether it is sure to contain the object)} in metres."""
    kinds, out = {o.id: o.kind for o in asset.info.objects}, {}
    for s in asset.index.surfaces:
        mesh = asset.meshes.get(s.id)
        if mesh is None or not len(mesh.positions):
            continue
        frame = np.reshape(s.frame, (4, 4))
        at = np.asarray(mesh.positions) @ frame[:3, :3].T + frame[:3, 3]
        low, high = at.min(0), at.max(0)
        if kinds[s.id] in ("sphere", "cylinder"):
            room = ROUND * np.linalg.norm(np.subtract(*reversed(s.bounds))) / 2
            low, high = low - room, high + room
        out[s.id] = low, high, kinds[s.id] in ("box", "mesh", "sphere", "cylinder")
    return out


def clearance(asset, oid, family, wanted):
    """The nearest object to `oid` and what hangs on it (`family`), or None when nothing else has a surface."""
    own, ids, boxes, sure = [], [], [], {}
    for one, (low, high, contains) in surrounding(asset).items():
        sure[one] = contains
        if one in family:
            own.append((low, high))
        else:
            ids.append(one)
            boxes.append((low, high))
    if not own or not ids:
        return None
    own, boxes = np.array(own, float), np.array(boxes, float)
    box = np.array((own[:, 0].min(0), own[:, 1].max(0)))
    found = gaps(box, boxes)
    n = int(found.argmin())
    move = after = None
    if found[n] < wanted:
        move = escape(box, boxes, wanted)
        if move is not None:
            then = box + move
            after = points(then, boxes[int(gaps(then, boxes).argmin())])
    a, b = points(box, boxes[n])

    def plain(p):
        return tuple(map(float, p))

    info = asset.info
    return Clearance(document=info.document, revision=info.revision, sha256=info.sha256, object=oid, other=ids[n],
                     source=plain(a), target=plain(b), wanted=wanted,
                     bound=sure[ids[n]] and all(sure.get(f, True) for f in family), move=None if move is None else plain(move),
                     after=None if after is None else (plain(after[0]), plain(after[1])))
