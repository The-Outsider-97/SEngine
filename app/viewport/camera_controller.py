"""Orbit camera in metres, +Z up. Pure mathematics, no toolkit."""

from dataclasses import dataclass, replace

import numpy as np

LIMIT = np.radians(89.5)


@dataclass(frozen=True)
class Camera:
    target: tuple = (0.0, 0.0, 0.5)
    distance: float = 6.0
    yaw: float = np.radians(-60)  # around +Z, from +X
    pitch: float = np.radians(18)
    fov: float = np.radians(40)
    ortho: bool = False

    @property
    def back(self):
        """Unit vector from the target to the eye."""
        c = np.cos(self.pitch)
        return np.array((c * np.cos(self.yaw), c * np.sin(self.yaw), np.sin(self.pitch)))

    @property
    def eye(self):
        return np.array(self.target) + self.back * self.distance

    def axes(self):
        """Right, up and back in world space."""
        right = np.array((-np.sin(self.yaw), np.cos(self.yaw), 0.0))
        return right, np.cross(self.back, right), self.back

    def view(self):
        out = np.eye(4)
        out[:3, :3] = self.axes()
        out[:3, 3] = -out[:3, :3] @ self.eye
        return out

    def projection(self, aspect):
        near, far = max(0.01, self.distance / 200), max(100.0, self.distance * 20)
        half = np.tan(self.fov / 2)
        out = np.zeros((4, 4))
        if self.ortho:
            h = half * self.distance
            out[0, 0], out[1, 1] = 1 / (h * aspect), 1 / h
            out[2, 2], out[2, 3] = -1 / far, 0.0  # symmetric depth keeps near objects visible
            out[3, 3] = 1
            return out
        out[0, 0], out[1, 1] = 1 / (half * aspect), 1 / half
        out[2, 2], out[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
        out[3, 2] = -1
        return out

    def orbit(self, dx, dy):
        pitch = float(np.clip(self.pitch + dy, -LIMIT, LIMIT))
        return replace(self, yaw=float(self.yaw - dx), pitch=pitch)

    def pan(self, dx, dy):
        """Move by a fraction of the view height."""
        right, up, _ = self.axes()
        span = 2 * np.tan(self.fov / 2) * self.distance
        return replace(self, target=tuple(np.array(self.target) + (-dx * right + dy * up) * span))

    def zoom(self, factor):
        return replace(self, distance=float(np.clip(self.distance * factor, 0.02, 5000)))

    def frame(self, lo, hi, aspect=1.5):
        """Fit a box without changing the viewing direction."""
        lo, hi = np.array(lo), np.array(hi)
        radius = max(0.05, np.linalg.norm(hi - lo) / 2)
        half = np.arctan(np.tan(self.fov / 2) * min(1, aspect))
        return replace(
            self,
            target=tuple(map(float, (lo + hi) / 2)),
            distance=float(radius / np.sin(half) * 1.05),
        )

    def project(self, points, width, height):
        """Pixels from the top left, and depth along the view (positive is visible)."""
        p = np.atleast_2d(points)
        clip = np.column_stack((p, np.ones(len(p)))) @ (
            self.projection(width / height) @ self.view()
        ).T
        depth = (np.array(self.eye) - p) @ self.back
        w = clip[:, 3:]
        w = np.where(np.abs(w) < 1e-9, 1e-9, w)
        ndc = clip[:, :2] / w
        pixels = np.column_stack(((ndc[:, 0] + 1) / 2 * width, (1 - ndc[:, 1]) / 2 * height))
        return pixels, np.ones(len(p)) if self.ortho else depth

    def ray(self, x, y, width, height):
        """Origin and unit direction through a pixel."""
        right, up, back = self.axes()
        half = np.tan(self.fov / 2)
        u = (2 * x / width - 1) * half * width / height
        v = (1 - 2 * y / height) * half
        if self.ortho:
            origin = self.eye + (right * u + up * v) * self.distance
            return origin, -back
        direction = right * u + up * v - back
        return self.eye, direction / np.linalg.norm(direction)

    def scale(self, point, height):
        """Metres per pixel at a point."""
        depth = self.distance if self.ortho else max(1e-6, (self.eye - np.array(point)) @ self.back)
        return 2 * np.tan(self.fov / 2) * depth / height

    @classmethod
    def from_matrix(cls, matrix, fov_degrees, distance):
        """Match a scene camera that looks along its local -Z."""
        back = np.array(matrix)[:3, 2]
        back = back / np.linalg.norm(back)
        eye = np.array(matrix)[:3, 3]
        return cls(
            target=tuple(map(float, eye - back * distance)),
            distance=float(distance),
            yaw=float(np.arctan2(back[1], back[0])),
            pitch=float(np.clip(np.arcsin(np.clip(back[2], -1, 1)), -LIMIT, LIMIT)),
            fov=float(np.radians(fov_degrees)),
        )
