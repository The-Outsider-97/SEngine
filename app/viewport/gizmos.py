"""Transform handles as pure geometry: outlines to draw, hit tests and drag results."""

from dataclasses import dataclass

import numpy as np

from ...geometry.placement import turn

SELECT, MOVE, ROTATE, SCALE = "select", "move", "rotate", "scale"
REACH = 88  # pixels
AXES = ("x", "y", "z")
PLANES = {"yz": 0, "zx": 1, "xy": 2}


@dataclass(frozen=True)
class Handle:
    name: str
    kind: str  # axis, plane, ring, centre
    points: np.ndarray  # pixels
    depth: float = 0.0


@dataclass(frozen=True)
class Gizmo:
    mode: str
    origin: np.ndarray
    axes: np.ndarray  # unit rows
    names: tuple = AXES  # handles that are active
    reach: int = REACH

    def layout(self, camera, width, height):
        """Screen outlines, far ones first."""
        size = camera.scale(self.origin, height) * self.reach
        spot, depth = camera.project(self.origin, width, height)
        if depth[0] <= 0:
            return []
        out = []
        view = -camera.back if camera.ortho else self._to(camera)
        for i, name in enumerate(AXES):
            if name not in self.names:
                continue
            axis = self.axes[i]
            if self.mode in (MOVE, SCALE):
                tip = self.origin + axis * size
                pixels, _ = camera.project(np.array((self.origin, tip)), width, height)
                if np.linalg.norm(pixels[1] - pixels[0]) > 12:
                    out.append(Handle(name, "axis", pixels, float(axis @ view)))
            elif self.mode == ROTATE:
                u, v = self.axes[(i + 1) % 3], self.axes[(i + 2) % 3]
                t = np.linspace(0, 2 * np.pi, 97)
                ring = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
                pixels, _ = camera.project(self.origin + ring * size * 0.86, width, height)
                # The half behind the pivot is hidden, unless the ring faces the viewer.
                front = ring @ view < 0.15 if abs(axis @ view) < 0.97 else np.ones(97, bool)
                for part in runs(front):
                    if len(part) > 2:
                        out.append(Handle(name, "ring", pixels[part]))
        if self.mode == MOVE:
            for name, i in PLANES.items():
                if name[0] not in self.names or name[1] not in self.names:
                    continue
                if abs(self.axes[i] @ view) < 0.12:
                    continue
                u, v = self.axes[(i + 1) % 3], self.axes[(i + 2) % 3]
                square = np.array([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)])
                corners = self.origin + (square[:, :1] * u + square[:, 1:] * v) * size
                out.append(Handle(name, "plane", camera.project(corners, width, height)[0]))
        if self.mode in (MOVE, SCALE) and len(self.names) == 3:
            out.append(Handle("all", "centre", spot))
        return sorted(out, key=lambda h: -h.depth)

    def _to(self, camera):
        d = self.origin - camera.eye
        return d / np.linalg.norm(d)

    def hit(self, camera, width, height, x, y):
        """The handle under the pointer, or None."""
        best, found = 9.0, None
        p = np.array((x, y), float)
        for h in self.layout(camera, width, height):
            if h.kind == "centre":
                d = np.linalg.norm(p - h.points[0]) - 4
            elif h.kind == "plane":
                d = 3.0 if inside(p, h.points) else 99.0
            else:
                d = segments(p, h.points)
            if d < best:
                best, found = d, h.name
        return found

    def drag(self, handle, camera, width, height, start, now, snap=None):
        """World matrix that moves the selection from the start pointer to the current one."""
        a, b = camera.ray(*start, width, height), camera.ray(*now, width, height)
        out = np.eye(4)
        if self.mode == MOVE:
            if handle in AXES:
                axis = self.axes[AXES.index(handle)]
                amount = self._along(axis, *b) - self._along(axis, *a)
                shift = axis * rounded(amount, snap)
            else:
                normal = camera.back if handle == "all" else self.axes[PLANES[handle]]
                p, q = self._plane(normal, *a), self._plane(normal, *b)
                if p is None or q is None:
                    return out
                shift = q - p
                if snap:
                    shift = rounded(self.axes @ shift, snap) @ self.axes
            out[:3, 3] = shift
        elif self.mode == ROTATE:
            axis = self.axes[AXES.index(handle)]
            angle = rounded(self._angle(axis, camera, width, height, start, now, a, b), snap)
            out[:3, :3] = turn(axis, angle)
            out[:3, 3] = self.origin - out[:3, :3] @ self.origin
        elif self.mode == SCALE:
            factor = np.ones(3)
            if handle == "all":
                factor[:] = np.exp((now[0] - start[0] - now[1] + start[1]) / 150)
            else:
                i = AXES.index(handle)
                axis = self.axes[i]
                before = self._along(axis, *a)
                factor[i] = self._along(axis, *b) / before if abs(before) > 1e-9 else 1.0
            factor = np.clip(rounded(factor, snap), 0.01, 100)
            out[:3, :3] = self.axes.T @ np.diag(factor) @ self.axes
            out[:3, 3] = self.origin - out[:3, :3] @ self.origin
        return out

    def _along(self, axis, origin, direction):
        """Distance along the axis line nearest to a ray."""
        w = self.origin - origin
        b = axis @ direction
        d = 1 - b * b
        if d < 1e-6:
            return 0.0
        return float((b * (direction @ w) - axis @ w) / d)

    def _plane(self, normal, origin, direction):
        d = direction @ normal
        if abs(d) < 1e-6:
            return None
        t = ((self.origin - origin) @ normal) / d
        return origin + direction * t if t > 0 else None

    def _angle(self, axis, camera, width, height, start, now, a, b):
        view = camera.back
        if abs(axis @ view) > 0.2:
            p, q = self._plane(axis, *a), self._plane(axis, *b)
            if p is not None and q is not None:
                p, q = p - self.origin, q - self.origin
                if min(np.linalg.norm(p), np.linalg.norm(q)) > 1e-9:
                    return float(np.arctan2(axis @ np.cross(p, q), p @ q))
        # Edge-on ring: follow the pointer along its visible direction.
        tangent = np.cross(axis, view)
        spots, _ = camera.project(np.array((self.origin, self.origin + tangent)), width, height)
        line = spots[1] - spots[0]
        line = line / (np.linalg.norm(line) or 1)
        return float(line @ (np.array(now) - start)) / (self.reach * 0.86)


def rounded(value, step):
    return np.round(np.asarray(value) / step) * step if step else value


def runs(mask):
    """Index runs where the mask holds. The ring closes, so the two ends join."""
    n = len(mask) - 1
    if mask.all():
        return [np.arange(n + 1)]
    if not mask.any():
        return []
    start = int(np.argmin(mask[:n]))
    order = (np.arange(n) + start) % n
    out, part = [], []
    for i in order:
        if mask[i]:
            part.append(i)
        elif part:
            out.append(np.array(part))
            part = []
    if part:
        out.append(np.array(part))
    return out


def segments(p, line):
    a, b = line[:-1], line[1:]
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(a + d * t[:, None] - p, axis=1).min())


def inside(p, polygon):
    a, b = polygon, np.roll(polygon, -1, 0)
    side = (b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[0] - a[:, 0])
    return bool((side >= 0).all() or (side <= 0).all())
