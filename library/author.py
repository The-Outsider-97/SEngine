"""Author the bundled test cell as native SGEO files.

Run with the worker interpreter and the pinned SLAI checkout on PYTHONPATH:
    python library/author.py library
Every shape is generated here. Lengths are metres, +Z is up, and a joint turns about its
own local Z. Identities derive from names, so a rebuild keeps them.
"""

import json
import math
import struct
import sys
import zlib
from pathlib import Path
from uuid import UUID, uuid5

import numpy as np

from slai_engine.domain.contracts.asset import (
    Animate, Body, Camera, Collider, Component, Light, Merge, Reparent, Source,
)
from slai_engine.domain.contracts.rig import Clip, Joint, Keyframe, Rig, Track
from slai_engine.utils.engine_helpers import digest
from slai_engine_worker import editing
from src.utils import sgeo

SPACE = UUID("6b1f0f5e-5f0f-4f0c-9a53-2f8f1c0b7a10")


def ident(*path):
    return uuid5(SPACE, "/".join(path))


# ---- Meshes: (vertices, faces, uv or None) ----


def merge(*meshes):
    v, f, uv, n = [], [], [], 0
    for mesh in meshes:
        v.append(mesh[0])
        f.append(mesh[1] + n)
        uv.append(mesh[2])
        n += len(mesh[0])
    return np.concatenate(v), np.concatenate(f), None if any(u is None for u in uv) else np.concatenate(uv)


def move(mesh, x=0, y=0, z=0, turn=None):
    v = mesh[0] if turn is None else mesh[0] @ np.asarray(turn).T
    return v + (x, y, z), mesh[1], mesh[2]


def rot(axis, degrees):
    a, (i, j) = math.radians(degrees), {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m = np.eye(3)
    m[i, i] = m[j, j] = math.cos(a)
    m[i, j], m[j, i] = -math.sin(a), math.sin(a)
    return m


def loft(rings, cap=True):
    """Closed rings of equal length, counter-clockwise seen from the far end."""
    k = len(rings[0])
    v = np.concatenate([np.asarray(r, float) for r in rings])
    f = []
    for i in range(len(rings) - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            f += [(a, b, b + k), (a, b + k, a + k)]
    if cap:
        base, top = len(v), len(v) + 1
        v = np.concatenate([v, [np.mean(rings[0], 0), np.mean(rings[-1], 0)]])
        end = (len(rings) - 1) * k
        for j in range(k):
            f += [(base, (j + 1) % k, j), (top, end + j, end + (j + 1) % k)]
    return v, np.array(f), None


def outline(points, radius, steps=5):
    """Round the corners of a convex counter-clockwise polygon."""
    p = np.asarray(points, float)
    out = []
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        u, w = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        half = math.acos(np.clip(u @ w, -1, 1)) / 2
        cut = radius / math.tan(half)
        start, centre = b + u * cut, b + (u + w) / np.linalg.norm(u + w) * radius / math.sin(half)
        t0 = math.atan2(*(start - centre)[::-1])
        for s in range(steps + 1):
            t = t0 + (math.pi - 2 * half) * s / steps
            out.append(centre + radius * np.array((math.cos(t), math.sin(t))))
    return np.array(out)


def prism(shape, height, bevel=0.0):
    """Extrude a convex outline along +Z with chamfered ends."""
    shape = np.asarray(shape, float)
    centre = shape.mean(0)

    def ring(z, inset):
        d = shape - centre
        r = np.linalg.norm(d, axis=1, keepdims=True)
        return np.column_stack((centre + d * (1 - inset / r), np.full(len(shape), z)))

    if not bevel:
        return loft([ring(0, 0), ring(height, 0)])
    return loft([ring(0, bevel), ring(bevel, 0), ring(height - bevel, 0), ring(height, bevel)])


def rect(x, y):
    return [(-x / 2, -y / 2), (x / 2, -y / 2), (x / 2, y / 2), (-x / 2, y / 2)]


def box(x, y, z, bevel=0.004):
    """Bottom centre at the origin."""
    b = min(bevel, x / 4, y / 4, z / 4)
    return prism(outline(rect(x, y), b, 2), z, b)


def lathe(profile, n=32):
    """(radius, z) pairs from bottom to top."""
    t = np.arange(n) * 2 * math.pi / n
    return loft([np.column_stack((r * np.cos(t), r * np.sin(t), np.full(n, z))) for r, z in profile])


def cylinder(r, h, bevel=0.006, n=32):
    return lathe([(r - bevel, 0), (r, bevel), (r, h - bevel), (r - bevel, h)], n)


def capsule(length, r0, r1, n=24):
    """Outline of a link between two pivots along +X."""
    lean = math.asin((r0 - r1) / length)
    a = np.linspace(math.pi / 2 - lean, 3 * math.pi / 2 + lean, n)
    b = np.linspace(-math.pi / 2 + lean, math.pi / 2 - lean, n)
    return np.concatenate((np.column_stack((r0 * np.cos(a), r0 * np.sin(a))),
                           np.column_stack((length + r1 * np.cos(b), r1 * np.sin(b)))))


def bolts(points, r=0.014, h=0.014):
    return merge(*[move(cylinder(r, h, h / 4, 6), *p) for p in points])


def ring_of(count, radius, z, phase=0.0):
    t = np.arange(count) * 2 * math.pi / count + phase
    return [(radius * math.cos(a), radius * math.sin(a), z) for a in t]


def tube(points, r, n=14):
    p = np.asarray(points, float)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    side = np.cross(d[0], (0.3, 1, 0.2))
    rings, t = [], np.arange(n) * 2 * math.pi / n
    for q, w in zip(p, d):
        side = side - w * (side @ w)
        side /= np.linalg.norm(side)
        other = np.cross(w, side)
        rings.append(q + r * (np.cos(t)[:, None] * side + np.sin(t)[:, None] * other))
    return loft(rings)


def curve(points, n=28):
    """Catmull-Rom through the given points."""
    p = np.asarray(points, float)
    p = np.concatenate(([2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]))
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1 : i + 3]
        for t in np.linspace(0, 1, n // (len(p) - 3), endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                              + (3 * b - a - 3 * c + d) * t**3))
    return out + [p[-2]]


def plane(x, y, tile):
    v = np.array([(-x / 2, -y / 2, 0), (x / 2, -y / 2, 0), (x / 2, y / 2, 0), (-x / 2, y / 2, 0)], float)
    return v, np.array([(0, 1, 2), (0, 2, 3)]), v[:, :2] / tile


def slab(x, y, z, tile):
    """Textured box with its top at zero."""
    faces = []
    for turn, a, b, c in ((np.eye(3), x, y, 0), (rot("x", 180), x, y, -z),
                          (rot("x", 90), x, z, y / 2), (rot("z", 180) @ rot("x", 90), x, z, y / 2),
                          (rot("z", 90) @ rot("x", 90), y, z, x / 2), (rot("z", -90) @ rot("x", 90), y, z, x / 2)):
        p = plane(a, b, tile)
        v = p[0] @ turn.T
        normal = turn @ (0, 0, 1)
        if abs(normal[2]) > 0.5:
            v = v + (0, 0, c)
        else:
            v = v + normal * c + (0, 0, -z / 2)
        faces.append((v, p[1], p[2]))
    return merge(*faces)


# ---- Textures ----


def noise(n, seed, cells=(4, 8, 16, 32, 64)):
    """Tileable value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n))
    for i, c in enumerate(cells):
        g = rng.random((c, c))
        t = np.arange(n) * c / n
        k, f = t.astype(int), t % 1
        f = f * f * (3 - 2 * f)
        a = g[k][:, k] * (1 - f) + g[k][:, (k + 1) % c] * f
        b = g[(k + 1) % c][:, k] * (1 - f) + g[(k + 1) % c][:, (k + 1) % c] * f
        out += (a * (1 - f[:, None]) + b * f[:, None]) / 1.6**i
    return (out - out.min()) / (out.max() - out.min())


def png(rgb):
    """Encode 8-bit RGB with the PNG up filter."""
    pixels = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    h, w, _ = pixels.shape
    rows = pixels.reshape(h, -1)
    delta = np.concatenate((rows[:1], rows[1:] - rows[:-1]))
    raw = np.column_stack((np.full(h, 2, np.uint8), delta)).tobytes()

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def tiles(n=512):
    shade = 0.80 + 0.12 * noise(n, 3) + 0.03 * np.random.default_rng(5).random((n, n))
    half = n // 2
    shade[:half, :half] *= 0.97
    shade[half:, half:] *= 1.03
    edge = np.minimum(np.arange(n) % half, half - 1 - np.arange(n) % half)
    joint = np.minimum(edge[:, None], edge[None])
    shade = np.where(joint < 2, 0.55, np.where(joint < 3, 0.75, shade))
    return png(shade[..., None] * np.array((1, 1.01, 1.03)))


def concrete(n=256, seed=11):
    speck = np.random.default_rng(seed).random((n, n))
    shade = 0.78 + 0.16 * noise(n, seed) - 0.10 * (speck > 0.985) + 0.03 * speck
    return png(np.repeat(shade[..., None], 3, 2))


def wood(n=256):
    y = np.arange(n)[:, None] / n
    grain = noise(n, 21, (4, 8))
    bands = 0.5 + 0.5 * np.sin(2 * np.pi * (8 * y + 0.7 * grain))
    fine = np.random.default_rng(23).random((n, 1)) * 0.5 + 0.5 * noise(n, 25, (16, 64))
    plank = np.where((np.arange(n) % 64 < 2)[:, None], 0.7, 1.0)
    shade = (0.80 + 0.10 * bands + 0.10 * fine) * plank
    return png(shade[..., None] * np.array((1.0, 0.97, 0.93)))


def stripes(n=128):
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    yellow = ((x + y) % n) < n // 2
    wear = 0.9 + 0.1 * noise(n, 31)
    return png(np.where(yellow[..., None], (0.93, 0.70, 0.12), (0.10, 0.10, 0.11)) * wear[..., None])


# ---- Documents ----

PAINT = {
    "Ceramic white": dict(base_color=(0.80, 0.80, 0.78, 1), metallic=0.0, roughness=0.38),
    "Slate blue": dict(base_color=(0.070, 0.115, 0.205, 1), metallic=0.15, roughness=0.42),
    "Safety orange": dict(base_color=(0.90, 0.24, 0.02, 1), metallic=0.0, roughness=0.42),
    "Dark steel": dict(base_color=(0.045, 0.05, 0.06, 1), metallic=0.6, roughness=0.45),
    "Bright steel": dict(base_color=(0.55, 0.56, 0.58, 1), metallic=0.95, roughness=0.32),
    "Cable black": dict(base_color=(0.018, 0.018, 0.02, 1), metallic=0.0, roughness=0.6),
    "Crate gray": dict(base_color=(0.175, 0.180, 0.190, 1), metallic=0.0, roughness=0.55),
    "Crate frame": dict(base_color=(0.105, 0.108, 0.116, 1), metallic=0.1, roughness=0.5),
    "Floor tile": dict(base_color=(0.120, 0.123, 0.130, 1), metallic=0.0, roughness=0.62),
    "Concrete": dict(base_color=(0.27, 0.27, 0.275, 1), metallic=0.0, roughness=0.85),
    "Wall gray": dict(base_color=(0.150, 0.165, 0.190, 1), metallic=0.0, roughness=0.9),
    "Column blue": dict(base_color=(0.075, 0.095, 0.130, 1), metallic=0.2, roughness=0.6),
    "Workbench oak": dict(base_color=(0.52, 0.30, 0.14, 1), metallic=0.0, roughness=0.6),
    "Cabinet gray": dict(base_color=(0.085, 0.095, 0.112, 1), metallic=0.3, roughness=0.5),
    "Tool bin blue": dict(base_color=(0.035, 0.075, 0.180, 1), metallic=0.0, roughness=0.5),
    "Hazard tape": dict(base_color=(1, 1, 1, 1), metallic=0.0, roughness=0.55),
    "Cardboard": dict(base_color=(0.42, 0.26, 0.13, 1), metallic=0.0, roughness=0.85),
}
TEXTURE = {"Floor tile": tiles, "Concrete": concrete, "Workbench oak": wood, "Hazard tape": stripes,
           "Wall gray": lambda: concrete(256, 17)}


class Author:
    def __init__(self, name):
        self.scope = name
        self.doc = sgeo.new(name, unit="m", document_id=str(ident(name)))
        self.materials = {}

    def material(self, name):
        if name not in self.materials:
            p = PAINT[name]
            args = {k: list(v) if isinstance(v, tuple) else v for k, v in p.items()}
            key = str(ident(self.scope, "material", name))
            self.doc.add_material(name, material_id=key, **args)
            if name in TEXTURE:
                image = self.doc.add_image(TEXTURE[name](), name=name,
                                           image_id=str(ident(self.scope, "image", name)))
                self.doc.set_texture(key, "base_color", image)
            self.materials[name] = key
        return self.materials[name]

    def add(self, name, mesh=None, material=None, parent=None, at=(0, 0, 0), turn=None, component=None):
        matrix = np.eye(4)
        matrix[:3, 3] = at
        if turn is not None:
            matrix[:3, :3] = turn
        path = (parent or "") + "/" + name
        key = str(ident(self.scope, path))
        options = dict(name=name, object_id=key, transform=[float(x) for x in matrix.flat],
                       parent=str(ident(self.scope, parent)) if parent else None)
        if component:
            options["metadata"] = {editing.COMPONENT: component.model_dump(mode="json", exclude_none=True)}
        if mesh is None:
            self.doc.add_group(**options)
        else:
            v, f, uv = mesh
            if uv is not None:
                options["uvs"] = np.round(uv, 6).tolist()
            self.doc.add_mesh(np.round(v, 6).tolist(), f.tolist(), material=self.material(material), **options)
        return path

    def finish(self):
        self.doc.validate("strict", raise_on_error=True)
        return self.doc


def solid(kind="convex", **options):
    return Component(collider=Collider(type=kind, **options))


def base_parts(a, parent):
    """Mounting plate and turntable, with the origin at floor level."""
    plate = prism(outline(rect(0.62, 0.62), 0.05, 6), 0.045, 0.008)
    drum = lathe([(0.235, 0.045), (0.235, 0.06), (0.215, 0.075), (0.205, 0.20), (0.198, 0.208)], 44)
    a.add("Mount", merge(plate, drum), "Slate blue", parent, component=solid())
    a.add("Collar", lathe([(0.190, 0.208), (0.196, 0.214), (0.196, 0.262), (0.186, 0.272)], 44),
          "Ceramic white", parent)
    a.add("Bolts", merge(bolts([(x, y, 0.045) for x in (-0.25, 0.25) for y in (-0.25, 0.25)], 0.026, 0.03),
                         bolts(ring_of(10, 0.222, 0.052), 0.010, 0.012)), "Bright steel", parent)


def hub(r, depth, y=0.0):
    """Blue motor cap facing local +Z and -Z."""
    cap = lathe([(r, -depth), (r, depth - 0.012), (r - 0.012, depth)], 40)
    lip = lathe([(r - 0.022, depth - 0.002), (r - 0.022, depth + 0.004), (r - 0.026, depth + 0.006)], 40)
    back = move(cap, turn=rot("x", 180))
    return merge(move(cap, y=y), move(lip, y=y), move(back, y=y))


def link_shell(length, r0, r1, depth, bevel=0.022):
    return move(prism(capsule(length, r0, r1), 2 * depth, bevel), z=-depth)


def robot_arm():
    a = Author("Robot Arm")
    root = a.add("Robot Arm")
    base = a.add("Base", parent=root)
    base_parts(a, base)
    pedestal = loft([np.column_stack((outline(rect(w, d), 0.045, 6), np.full(28, z + 0.272)))
                     for w, d, z in ((0.27, 0.25, 0), (0.275, 0.255, 0.012), (0.25, 0.215, 0.20),
                                     (0.24, 0.20, 0.27))])
    a.add("Pedestal", pedestal, "Ceramic white", base, component=solid())
    hose = tube(curve([(-0.20, 0.10, 0.03), (-0.27, 0.12, 0.10), (-0.25, 0.13, 0.34), (-0.21, 0.13, 0.52),
                       (-0.10, 0.13, 0.62)], 30), 0.016)
    a.add("Hose", merge(hose, move(hose, 0.045, 0.02, 0)), "Cable black", base)

    upright = rot("x", 90)
    shoulder = a.add("Shoulder", parent=base, at=(0, 0, 0.58), turn=upright @ rot("z", 58))
    a.add("Shoulder motor", hub(0.142, 0.152), "Slate blue", shoulder)
    a.add("Upper arm", link_shell(0.66, 0.128, 0.098, 0.088), "Ceramic white", shoulder, component=solid())
    a.add("Shoulder bolts", merge(bolts(ring_of(8, 0.098, 0.156), 0.008, 0.007),
                                  bolts([(0.30, 0.055, 0.086), (0.30, -0.055, 0.086), (0.46, 0.048, 0.086),
                                         (0.46, -0.048, 0.086)], 0.008, 0.007)), "Dark steel", shoulder)
    elbow = a.add("Elbow", parent=shoulder, at=(0.66, 0, 0), turn=rot("z", -84))
    a.add("Elbow motor", hub(0.108, 0.120), "Slate blue", elbow)
    fore = merge(link_shell(0.20, 0.096, 0.088, 0.078),
                 loft([np.column_stack((np.full(28, x), outline(rect(w, d), 0.035, 6)))
                       for x, w, d in ((0.10, 0.175, 0.150), (0.12, 0.185, 0.160), (0.36, 0.145, 0.130),
                                       (0.44, 0.13, 0.12))]))
    a.add("Forearm", fore, "Ceramic white", elbow, component=solid())
    a.add("Elbow bolts", merge(bolts(ring_of(8, 0.074, 0.124), 0.007, 0.006),
                               bolts([(0.20, 0.05, 0.074), (0.20, -0.05, 0.074), (0.34, 0.035, 0.062),
                                      (0.34, -0.035, 0.062)], 0.007, 0.006)), "Dark steel", elbow)
    wrist = a.add("Wrist", parent=elbow, at=(0.52, 0, 0), turn=rot("z", -58))
    a.add("Wrist motor", hub(0.064, 0.082), "Slate blue", wrist)
    a.add("Wrist housing", link_shell(0.10, 0.076, 0.062, 0.062, 0.016), "Ceramic white", wrist,
          component=solid())
    a.add("Wrist flange", move(lathe([(0.052, 0), (0.058, 0.006), (0.058, 0.050), (0.046, 0.056),
                                      (0.046, 0.085)], 40), 0.135, turn=rot("y", 90)), "Dark steel", wrist)
    gripper = a.add("Gripper", parent=wrist, at=(0.22, 0, 0))
    palm = merge(move(box(0.09, 0.15, 0.075, 0.012), turn=rot("y", 90), x=0),
                 move(cylinder(0.024, 0.10, 0.004, 24), 0.055, 0.045, -0.05),
                 move(cylinder(0.024, 0.10, 0.004, 24), 0.055, -0.045, -0.05))
    a.add("Palm", palm, "Safety orange", gripper, component=solid())
    claw = [[(0.0, -0.022), (0.075, 0.018), (0.075, 0.058), (0.0, 0.022)],
            [(0.068, 0.018), (0.150, -0.018), (0.152, 0.004), (0.080, 0.058)]]
    fingers = []
    for side, name in ((1, "Finger left"), (-1, "Finger right")):
        shape = merge(*[move(prism(outline(np.array(p), 0.005, 3), 0.034, 0.004), z=-0.017) for p in claw])
        if side < 0:
            shape = move(shape, turn=rot("x", 180))
        fingers.append(a.add(name, shape, "Safety orange", gripper, at=(0.055, 0.045 * side, 0),
                             component=solid()))
    a.add("Finger pins", merge(*[move(cylinder(0.011, 0.112, 0.002, 16), 0.055, y, -0.056)
                                 for y in (0.045, -0.045)]), "Dark steel", gripper)

    def key(t, degrees):
        return Keyframe(time=float(t), value=(math.radians(degrees),))

    def joint(path, low, high):
        return Joint(object=ident("Robot Arm", path), kind="revolute", lower=math.radians(low),
                     upper=math.radians(high))

    def track(path, *values):
        return Track(object=ident("Robot Arm", path), property="joint",
                     keys=tuple(key(t, d) for t, d in values))

    reach = Clip(id=ident("clip", "Arm reach"), name="Arm reach", duration=4.0, tracks=(
        track(shoulder, (0, 0), (1, -14), (2, -30), (4, 0)),
        track(elbow, (0, 0), (1, 22), (2, 34), (4, 0)),
        track(wrist, (0, 0), (1, -8), (2, -4), (4, 0))))
    grip = Clip(id=ident("clip", "Grip"), name="Grip", duration=2.0, tracks=(
        track(fingers[0], (0, 0), (0.8, 24), (1.2, 24), (2, 0)),
        track(fingers[1], (0, 0), (0.8, -24), (1.2, -24), (2, 0))))
    rig = Rig(joints=(joint(shoulder, -80, 80), joint(elbow, -135, 135), joint(wrist, -120, 120),
                      joint(fingers[0], -10, 40), joint(fingers[1], -40, 10)),
              clips=(reach, grip), active=reach.id)
    a.finish()
    return editing.apply(a.doc, (Animate(op="animate", value=rig),), None)


def base():
    a = Author("Base")
    base_parts(a, a.add("Base"))
    return a.finish()


def crate():
    a = Author("Crate")
    x, y, z = 0.6, 0.4, 0.4
    body = [move(box(x - 0.05, y - 0.05, z - 0.075, 0.006), z=0.045),
            move(box(x - 0.012, y - 0.012, 0.035, 0.006), z=z - 0.035)]
    for px in (-0.14, 0.0, 0.14):
        body.append(move(box(0.03, y - 0.022, z - 0.11, 0.005), px, 0, 0.055))
    for py in (-0.07, 0.07):
        body.append(move(box(x - 0.022, 0.03, z - 0.11, 0.005), 0, py, 0.055))
    component = Component(body=Body(mass=2.0, friction=0.5), collider=Collider(type="box", size=(x, y, z),
                                                                              center=(0.0, 0.0, z / 2)))
    root = a.add("Crate", merge(*body), "Crate gray", component=component)
    frame = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * (x / 2 - 0.025), sy * (y / 2 - 0.025)
            frame += [move(box(0.05, 0.05, z - 0.02, 0.006), cx, cy, 0.01)]
            frame += [move(box(0.062, 0.062, 0.06, 0.008), sx * (x / 2 - 0.031), sy * (y / 2 - 0.031), h)
                      for h in (0.0, z - 0.06)]
    for sy in (-1, 1):
        frame += [move(box(x - 0.1, 0.028, 0.035, 0.005), 0, sy * (y / 2 - 0.014), h) for h in (0.028, z - 0.05)]
        frame.append(move(box(0.13, 0.012, 0.035, 0.005), -0.07, sy * (y / 2 - 0.022), 0.285))
    for sx in (-1, 1):
        frame += [move(box(0.028, y - 0.1, 0.035, 0.005), sx * (x / 2 - 0.014), 0, h) for h in (0.028, z - 0.05)]
    a.add("Crate frame", merge(*frame), "Crate frame", root)
    a.add("Crate bolts", merge(*[move(cylinder(0.007, 0.006, 0.0015, 12), sx * (x / 2 - 0.031) , -y / 2, h,
                                      rot("x", 90)) for sx in (-1, 1) for h in (0.03, z - 0.03)]),
          "Dark steel", root)
    return a.finish()


def ground():
    a = Author("Ground")
    a.add("Ground", slab(9.0, 7.0, 0.1, 1.2), "Floor tile", component=solid("box"))
    return a.finish()


def workshop(a, root):
    """Fixed surroundings. Meshes share one object per material."""
    room = a.add("Workshop", parent=root)
    wall = 3.2
    back = (plane(9.0, wall, 2.0)[0] @ rot("x", 90).T + (0, 2.6, wall / 2), plane(9, wall, 2)[1],
            plane(9.0, wall, 2.0)[2])
    side = plane(7.0, wall, 2.0)
    left = (side[0] @ (rot("z", 90) @ rot("x", 90)).T + (-3.6, 0, wall / 2), side[1], side[2])
    a.add("Walls", merge(back, left), "Wall gray", room)
    columns = [move(box(0.30, 0.22, wall, 0.01), x, 2.50) for x in (-3.45, -0.95, 1.45, 3.9)]
    columns.append(move(box(9.0, 0.05, 0.14, 0.01), 0, 2.58))
    columns.append(move(box(0.05, 7.0, 0.14, 0.01), -3.58, 0))
    a.add("Columns", merge(*columns), "Column blue", room)
    a.add("Plinth", move(slab(1.15, 1.15, 0.25, 1.0), z=0.25), "Concrete", room, component=solid("box"))
    a.add("Plinth bolts", bolts([(x, y, 0.25) for x in (-0.48, 0.48) for y in (-0.48, 0.48)], 0.026, 0.03),
          "Bright steel", room)
    line = plane(0.10, 1.0, 1.0)

    def tape(x0, y0, x1, y1):
        length = math.hypot(x1 - x0, y1 - y0)
        v = line[0] * (1, length, 1) @ rot("z", math.degrees(math.atan2(y1 - y0, x1 - x0)) - 90).T
        uv = np.array([(0, 0), (0.5, 0), (0.5, length * 5), (0, length * 5)], float)
        return v + ((x0 + x1) / 2, (y0 + y1) / 2, 0.002), line[1], uv

    a.add("Floor marking", merge(tape(-3.3, 1.25, 3.6, 1.25), tape(2.35, -3.3, 2.35, 1.2),
                                 tape(-2.35, -3.3, -2.35, 1.2)), "Hazard tape", room)

    # Workbench with drawers, tool board and bins.
    bx, by = -2.05, 2.05
    top = slab(1.9, 0.75, 0.06, 0.8)
    a.add("Bench top", move(top, bx, by, 0.92), "Workbench oak", room)
    steel = [move(box(0.06, 0.06, 0.86), bx + sx * 0.88, by + sy * 0.31) for sx in (-1, 1) for sy in (-1, 1)]
    steel += [move(box(0.62, 0.62, 0.78), bx - 0.32, by, 0.08), move(box(1.8, 0.62, 0.03), bx, by, 0.14)]
    steel += [move(box(1.35, 0.025, 0.85), bx - 0.05, 2.56, 1.25)]
    a.add("Bench frame", merge(*steel), "Cabinet gray", room)
    drawers = [move(box(0.54, 0.02, 0.16, 0.006), bx - 0.32, by - 0.315, 0.11 + 0.185 * i) for i in range(4)]
    a.add("Bench drawers", merge(*drawers), "Column blue", room)
    metal = [move(box(0.34, 0.02, 0.018, 0.004), bx - 0.32, by - 0.335, 0.225 + 0.185 * i) for i in range(4)]
    for i in range(5):
        wx, size = bx + 0.02 + 0.13 * i, 0.30 - 0.03 * i
        metal += [move(box(0.028, 0.012, size, 0.004), wx, 2.535, 1.55),
                  move(lathe([(0.032, 0), (0.032, 0.012)], 20), wx, 2.541, 1.54, rot("x", 90)),
                  move(prism(outline([(-0.034, 0), (0.034, 0), (0.026, 0.05), (-0.026, 0.05)], 0.006), 0.012),
                       wx, 2.541, 1.53 + size, rot("x", 90))]
    a.add("Hand tools", merge(*metal), "Bright steel", room)
    bins = [move(box(0.17, 0.15, 0.10, 0.008), bx + 0.40 + 0.19 * i, by + 0.2, 0.92 + 0.11 * j)
            for i in range(3) for j in range(2)]
    a.add("Tool bins", merge(*bins), "Tool bin blue", room)

    def tote(x, y, z, w=0.42, d=0.34, h=0.26):
        return merge(move(box(w - 0.04, d - 0.04, h - 0.03, 0.01), x, y, z),
                     move(box(w, d, 0.04, 0.008), x, y, z + h - 0.04))

    sx0, sy0 = 2.65, 2.15
    totes = [tote(bx + 0.35, by, 0.17, 0.44, 0.5, 0.42), tote(bx + 0.72, by, 0.17, 0.3, 0.5, 0.36),
             tote(sx0 - 0.02, sy0, 1.33, 0.62, 0.36, 0.30), tote(sx0 + 0.05, sy0, 0.77, 0.66, 0.38, 0.34)]
    a.add("Storage totes", merge(*totes), "Crate gray", room)
    a.add("Carton", merge(move(box(0.34, 0.32, 0.26, 0.003), sx0 - 0.28, sy0, 0.21)), "Cardboard", room)
    shelf = [move(box(0.05, 0.05, 2.0), sx0 + sx * 0.62, sy0 + sy * 0.24) for sx in (-1, 1) for sy in (-1, 1)]
    shelf += [move(box(1.28, 0.52, 0.035), sx0, sy0, z) for z in (0.17, 0.73, 1.29, 1.85)]
    a.add("Shelving", merge(*shelf), "Column blue", room)


def test_cell(files):
    a = Author("Articulated test cell")
    root = a.add("Test Cell")
    workshop(a, root)
    # Camera and light look along their local -Z.
    eye, target = np.array((1.35, -3.75, 1.75)), np.array((0.42, 0.3, 0.72))
    back = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)
    a.add("Camera", parent=root, at=eye, turn=np.column_stack((right, np.cross(back, right), back)),
          component=Component(camera=Camera(fov=38.0)))
    sun = np.array((-0.42, -0.62, 1.0)) / np.linalg.norm((-0.42, -0.62, 1.0))
    right = np.cross((0, 0, 1), sun)
    right /= np.linalg.norm(right)
    a.add("Key Light", parent=root, at=sun * 4, turn=np.column_stack((right, np.cross(sun, right), sun)),
          component=Component(light=Light(kind="sun", colour=(1.0, 0.965, 0.91), intensity=3.2)))
    doc = a.finish()
    top = ident("Articulated test cell", root)
    for name, file, at in (("Ground", "ground", (0, 0, 0)), ("Robot Arm", "robot_arm", (0, 0, 0.25)),
                           ("Crate", "crate", (1.12, -0.12, 0))):
        data = files[file]
        matrix = np.eye(4)
        matrix[:3, 3] = at
        key = ident("cell", name)
        doc = editing.apply(doc, (
            Merge(op="merge", id=key, name=name, transform=tuple(map(float, matrix.flat)),
                  source=Source(name=f"{file}.sgeo", sha256=digest(data))),
            Reparent(op="reparent", id=key, value=top)), sgeo.SGEODocument.from_bytes(data))
    return doc


def empty():
    return Author("Untitled scene").finish()


PLACE = {"empty": "templates", "robot_arm": "rigs", "base": "geometry", "crate": "geometry", "ground": "environments",
         "test_cell": "environments"}


def main(folder):
    files = {}
    for name, make in (("robot_arm", robot_arm), ("base", base), ("crate", crate), ("ground", ground),
                       ("empty", empty)):
        files[name] = make().dumps()
    files["test_cell"] = test_cell(files).dumps()
    record = {}
    for name, data in files.items():
        doc = sgeo.SGEODocument.from_bytes(data, mode="read")
        doc.validate("strict", raise_on_error=True)
        path = Path(folder) / PLACE[name] / f"{name}.sgeo"
        path.write_bytes(data)
        record[path.relative_to(folder).as_posix()] = {"sha256": digest(data), "size": len(data)}
        print(name, len(data), "bytes,", len(doc), "objects")
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    (Path(folder) / "index.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1])
