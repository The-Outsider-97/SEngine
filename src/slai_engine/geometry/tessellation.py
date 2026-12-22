"""One SLAI tessellation per surface. Positions relative to the source pivot."""

import numpy as np

from ..domain.contracts.world import metres


def matrix(doc, oid):
    world = np.asarray(doc.world_transform(oid), dtype="<f8").reshape(4, 4).copy()
    world[:3, 3] *= metres(1, doc.unit)
    if (
        not np.isfinite(world).all()
        or not np.array_equal(world[3], [0, 0, 0, 1])
        or np.linalg.cond(world[:3, :3]) > 1e12
        or np.max(abs(world[:3, 3])) > 50000
    ):
        raise ValueError("invalid or ill-conditioned transform")
    return world


def split(world):
    """Rigid frame and the remaining linear part, with frame @ linear == world.

    Mirrored, sheared or stretched objects keep world axes and bake the whole linear part.
    """
    linear = world[:3, :3]
    frame = np.eye(4)
    frame[:3, 3] = world[:3, 3]
    det = np.linalg.det(linear)
    scale = np.cbrt(det)
    if det <= 0 or np.abs(linear.T @ linear / scale**2 - np.eye(3)).max() > 1e-9:
        return frame, linear
    u, _, vt = np.linalg.svd(linear)
    frame[:3, :3] = u @ vt
    return frame, frame[:3, :3].T @ linear


def euler(rotation):
    """Intrinsic xyz angles, the native entity convention."""
    r = np.asarray(rotation)
    y = np.arcsin(np.clip(r[0, 2], -1, 1))
    if abs(r[0, 2]) > 1 - 1e-12:
        return (np.arctan2(r[2, 1], r[1, 1]), y, 0.0)
    return (np.arctan2(-r[1, 2], r[2, 2]), y, np.arctan2(-r[0, 1], r[0, 0]))


def normals(v, f):
    if (
        not len(v)
        or not len(f)
        or f.max() >= len(v)
        or not np.isfinite(v).all()
        or abs(v).max() > 50000
    ):
        raise ValueError("invalid topology or coordinates")
    a, b, c = v[f].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    length = np.linalg.norm(cross, axis=1)
    if (
        length
        <= np.maximum(
            1e-24, 1e-14 * np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - a, axis=1)
        )
    ).any():
        raise ValueError("degenerate triangle")
    return cross / length[:, None]


def evaluate(doc, oid, linear, segments):
    mesh = doc.tessellate(
        oid, radial_segments=segments, latitude_bands=segments // 2, uvs=True
    )
    if max(len(mesh["vertices"]), len(mesh["faces"])) > 500000:
        raise ValueError("mesh quota")
    v = np.asarray(mesh["vertices"], dtype="<f8") @ linear.T * metres(1, doc.unit)
    f = np.asarray(mesh["faces"], dtype="<u4")
    if np.linalg.det(linear) < 0:
        f = f[:, [0, 2, 1]]
    uv = np.asarray(mesh.get("uvs", []), dtype="<f8").reshape(-1, 2)
    if len(uv) not in (0, len(v)) or not np.isfinite(uv).all():
        raise ValueError("invalid UV")
    return v, f, normals(v, f), uv
