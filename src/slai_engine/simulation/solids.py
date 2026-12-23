"""The collider that an object of a compiled document uses."""

import numpy as np

from ..domain.contracts.asset import Collider
from ..utils.engine_errors import EngineError

RAYS = 246  # directions of a hull
CHUNK = 8192  # points weighed at once, so a large mesh needs 16 MB instead of a gigabyte


def outline(asset, obj, rays=RAYS):
    """(shape, center, full extents, hull) in the frame of the object, or None. Raises when it cannot be built."""
    component = obj.component
    if component is None or component.body is None and component.collider is None:
        return None
    collider = component.collider or Collider(type="box")
    if collider.type == "none":
        if component.body is not None:
            raise EngineError("validation", reason="body_shape")
        return None
    points = asset.buffers[obj.id][0] if obj.id in asset.buffers else None
    if points is None and (collider.size is None or collider.type == "convex"):
        raise EngineError("validation", reason="body_mesh")
    lo, hi = (points.min(0), points.max(0)) if points is not None else (np.zeros(3),) * 2
    center = np.array(collider.center) if collider.center else (lo + hi) / 2
    size = np.array(collider.size) if collider.size else np.maximum(hi - lo, 0.002)
    if collider.type == "sphere":
        size = np.full(3, size.max())
    found = None
    if collider.type == "convex":
        found = hull(points, rays)
        center = np.zeros(3)
    return collider.type, center, size, found


def directions(count):
    """Evenly spread unit vectors, and the six main directions."""
    count -= 6
    n = np.arange(count) + 0.5
    polar, turn = np.arccos(1 - 2 * n / count), np.pi * (1 + 5**0.5) * n
    rays = np.stack((np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)), 1)
    return np.concatenate((rays, np.eye(3), -np.eye(3)))


def hull(points, rays=RAYS):
    """Extreme points in evenly spread directions. Exact when the mesh is small."""
    points = np.unique(points, axis=0)
    if len(points) <= min(256, rays + 10):
        return points
    rays = directions(rays)
    best, where = np.full(len(rays), -np.inf), np.zeros(len(rays), int)
    for start in range(0, len(points), CHUNK):
        reach = points[start : start + CHUNK] @ rays.T
        top = reach.argmax(0)
        value = reach[top, np.arange(len(rays))]
        better = value > best
        best[better], where[better] = value[better], top[better] + start
    return points[np.unique(where)]
