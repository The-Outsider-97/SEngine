"""Position, rotation and scale of a transform. Angles are intrinsic xyz in degrees."""

import numpy as np

from .tessellation import euler


def turn(axis, angle):
    """Rotation matrix around a unit axis, in radians."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def compose(position, rotation, scale):
    x, y, z = np.radians(rotation)
    out = np.eye(4)
    out[:3, :3] = (
        turn((1, 0, 0), x) @ turn((0, 1, 0), y) @ turn((0, 0, 1), z)
    ) @ np.diag(np.asarray(scale, float))
    out[:3, 3] = position
    return out


def decompose(matrix):
    """(position, rotation, scale), or None for the last two when the matrix is sheared."""
    matrix = np.reshape(matrix, (4, 4))
    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    if np.linalg.det(linear) < 0:
        scale = scale * (-1, 1, 1)
    axes = linear / scale
    if np.abs(axes.T @ axes - np.eye(3)).max() > 1e-6:
        return matrix[:3, 3].copy(), None, None
    return matrix[:3, 3].copy(), np.degrees(euler(axes)), scale


def rigid_axes(matrix):
    """Unit axes of a transform as rows, orthogonal even when it is sheared."""
    x, y, _ = np.asarray(matrix)[:3, :3].T
    x = x / np.linalg.norm(x)
    y = y - x * (x @ y)
    y = y / np.linalg.norm(y)
    return np.array((x, y, np.cross(x, y)))
