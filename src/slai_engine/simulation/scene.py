"""One scene for every simulation: the solids and joints of a compiled document as native bodies.

Joints of the rig become native joints. Solids below a joint or a dynamic body are welded to it,
and everything else stands still. Nothing here writes to the document.
"""

import math

import numpy as np

from .. import _native as native
from ..domain.contracts.authored import Mount, Part, SceneModel, label
from ..domain.contracts.world import metres
from ..geometry.tessellation import euler, split
from ..utils.engine_errors import EngineError
from .solids import RAYS, outline

DIGITS = 9  # stored lengths, so a scene has the same identity on every computer
DEEP = 0.005  # metres of overlap that a free body may have at the start
TURNS = 4 * math.pi
HULLS = 16000  # hull points of one scene


def refuse(reason):
    return EngineError("validation", reason=reason)


def rounded(values):
    return tuple(round(float(v), DIGITS) + 0.0 for v in values)


def turn(axis, angle):
    """Rotation about a unit axis."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = 1 - c
    out = np.eye(4)
    out[:3, :3] = ((c + x * x * k, x * y * k - z * s, x * z * k + y * s),
                   (y * x * k + z * s, c + y * y * k, y * z * k - x * s),
                   (z * x * k - y * s, z * y * k + x * s, c + z * z * k))
    return out


def shifted(vector):
    out = np.eye(4)
    out[:3, 3] = vector
    return out


def matrix(position, rotation):
    """Rigid frame from a position and intrinsic xyz angles."""
    out = np.eye(4)
    for axis, angle in zip(np.eye(3), rotation):
        out = out @ turn(axis, angle)
    out[:3, 3] = position
    return out


def motion(part, value):
    """What a joint value does to the frame of its part."""
    return turn(part.axis, value) if part.kind == "hinge" else shifted(value * np.array(part.axis))


def volume(points, faces):
    """Enclosed volume of a closed mesh. An open one counts as half of its box."""
    a, b, c = points[faces].transpose(1, 0, 2)
    inside = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6
    box = float(np.prod(np.ptp(points, axis=0)))
    return inside if 1e-3 * box < inside <= box * 1.001 else box / 2


class _Compiler:
    def __init__(self, asset, density):
        self.asset, self.info, self.density = asset, asset.info, density
        info = asset.info
        self.objects = {o.id: o for o in info.objects}
        self.worlds = {s.id: np.reshape(s.world_si, (4, 4)) for s in asset.index.surfaces}
        self.frames = {s.id: np.reshape(s.frame, (4, 4)) for s in asset.index.surfaces}
        self.parts, self.poses, self.notes = [], [], []
        self.names, self.where = set(), {}

    def line(self, oid):
        """An object and its ancestors, nearest first."""
        while oid is not None:
            yield oid
            oid = self.objects[oid].parent

    def order(self):
        """Every object after its parent."""
        return sorted(self.info.objects, key=lambda o: sum(1 for _ in self.line(o.id)))

    def run(self):
        solids = {}
        convex = sum(1 for o in self.info.objects if o.component and o.component.collider
                     and o.component.collider.type == "convex")
        detail = min(RAYS, max(26, HULLS // max(1, convex)))
        if detail < RAYS:
            self.notes.append(f"{convex} convex solids share the shape budget, {detail} directions each.")
        for obj in self.info.objects:
            found = outline(self.asset, obj, detail)
            if found is not None:
                solids[obj.id] = found
        joints = {j.object: j for j in (self.info.rig.joints if self.info.rig else ())
                  if j.kind != "fixed" and j.lower < j.upper}
        carried = set()
        for oid in solids:
            for above in self.line(oid):
                if above in joints:
                    carried.add(above)
                    break
                body = self.objects[above].component and self.objects[above].component.body
                if above in solids and body and body.dynamic and not any(a in joints for a in self.line(above)):
                    break
        for oid in [o for o in joints if o not in carried]:
            if any(oid in list(self.line(other))[1:] for other in carried):
                raise refuse("joint_empty")
            self.notes.append(f"{self.objects[oid].name[:120]} moves no solid object and stays fixed.")
            del joints[oid]
        if not solids:
            raise EngineError("validation", reason="run_bodies")
        carrier = {}  # object: part that moves it, or None
        for obj in self.order():
            above = carrier.get(obj.parent)
            if obj.id in joints:
                above = self.joint(obj, joints[obj.id], above)
            if obj.id in solids:
                part = self.solid(obj, solids[obj.id], above)
                if self.parts[part].kind == "free":
                    above = part
            carrier[obj.id] = above
        self.carrier = carrier
        self.separate()
        return self.finish()

    def add(self, name, pose, parent, **values):
        base = np.eye(4) if parent is None else np.linalg.inv(self.poses[parent])
        local = base @ pose
        name = label(name, self.names)
        self.names.add(name)
        self.parts.append(Part(name=name, parent=parent, position=rounded(local[:3, 3]),
                               rotation=rounded(euler(local[:3, :3])), **values))
        self.poses.append(pose)
        return len(self.parts) - 1

    def joint(self, obj, joint, parent):
        """The moving frame of a joint, at joint value zero."""
        world = self.worlds[obj.id]
        frame, linear = split(world)
        if np.abs(linear - linear[0, 0] * np.eye(3)).max() > 1e-6 or linear[0, 0] <= 0:
            raise refuse("joint_scale")
        axis = np.array(joint.axis, float)
        axis /= math.sqrt(float(axis @ axis))
        turns = joint.kind == "revolute"
        unit = 1.0 if turns else metres(1, self.info.unit) * linear[0, 0]
        lower, upper, value = (v * unit for v in (joint.lower, joint.upper, joint.value))
        if turns:
            lower, upper = max(lower, -TURNS), min(upper, TURNS)
            back = turn(axis, -value)
        else:
            lower, upper = max(lower, -1000.0), min(upper, 1000.0)
            back = shifted(-value * axis)
        low, high, now = rounded((lower, upper, value))
        if not low <= now <= high or low >= high:
            raise refuse("joint_range")
        return self.add(obj.name, self.now(parent, frame) @ back, parent, object=obj.id, kind="hinge" if turns else "slide",
                        axis=rounded(axis), lower=low, upper=high, value=now)

    def solid(self, obj, found, above):
        shape, center, size, hull = found
        body = obj.component.body
        pose = self.now(above, self.frames[obj.id] @ shifted(center))
        values = dict(object=obj.id, shape=shape, half=rounded(np.maximum(size / 2, 0.001)))
        if hull is not None:
            values["hull"] = tuple(rounded(p) for p in hull)
        if body is not None:
            values.update(friction=body.friction, restitution=body.restitution)
        kind = "static" if above is None else "weld"
        if body is not None and body.dynamic and (above is None or not self.jointed(above)):
            kind, above = "free", None
        if kind != "static":
            values["mass"] = round(max(0.001, body.mass if body is not None and body.dynamic
                                       else self.weigh(obj, shape, size)), 6)
            if values["mass"] > 1e5:
                raise refuse("part_mass")
        moved = any(p.object == obj.id for p in self.parts)
        return self.add(f"{obj.name[:14]} body" if moved else obj.name, pose, above, kind=kind, **values)

    def jointed(self, part):
        while part is not None:
            if self.parts[part].joint:
                return True
            part = self.parts[part].parent
        return False

    def now(self, above, pose):
        """The pose that a solid of the document has while every joint above it is at zero."""
        if above is None:
            return pose
        pose, part, zero = self.now(self.parts[above].parent, pose), self.parts[above], self.poses[above]
        if not part.joint:
            return pose
        return zero @ np.linalg.inv(zero @ motion(part, part.value)) @ pose

    def weigh(self, obj, shape, size):
        if shape == "box":
            amount = float(np.prod(size))
        elif shape == "sphere":
            amount = math.pi / 6 * float(size[0]) ** 3
        else:
            v, f, _, _ = self.asset.buffers[obj.id]
            amount = volume(np.asarray(v), np.asarray(f))
        return amount * self.density

    def root(self, i):
        while self.parts[i].parent is not None:
            i = self.parts[i].parent
        return i

    def separate(self):
        """Parts of a mechanism that touch while it rests may touch. They would lock it otherwise."""
        world, handles, _ = build(self.parts)
        world.start()
        snap = world.snapshot()
        slots = {h.slot: i for i, h in enumerate(handles)}  # native bodies are made level by level, not in this order
        apart = {}
        free = 0
        for event in snap.events:
            a, b = sorted((slots[event.a.slot], slots[event.b.slot]))
            if "free" in (self.parts[self.root(a)].kind, self.parts[self.root(b)].kind) and self.root(a) != self.root(b):
                free += 1
                continue
            apart.setdefault(a, set()).add(b)
        for a, others in apart.items():
            self.parts[a] = self.parts[a].model_copy(update={"apart": tuple(sorted(others))})
        count = sum(map(len, apart.values()))
        if count:
            self.notes.append(f"{count} pairs of parts touch at rest and do not collide with each other.")
            world = build(self.parts)[0]
            world.start()
            snap = world.snapshot()
        if free and snap.stats.depth > DEEP:
            self.notes.append(f"A free body starts {snap.stats.depth * 1000:.0f} mm inside another solid.")

    def finish(self):
        info, mounts = self.info, []
        index = {o.id: i for i, o in enumerate(info.objects)}
        for obj in info.objects:
            above, frame = self.carrier[obj.id], self.frames[obj.id]
            if above is not None:
                frame = np.linalg.inv(self.poses[above]) @ self.now(above, frame)
            mounts.append(Mount(object=obj.id, name=obj.name[:80] or "Object", part=above,
                                parent=index[obj.parent] if obj.parent else None,
                                position=rounded(frame[:3, 3]), rotation=rounded(euler(frame[:3, :3]))))
        return SceneModel(document=info.document, revision=info.revision, sha256=info.sha256,
                          parts=tuple(self.parts), mounts=tuple(mounts), notes=tuple(self.notes[:64]))


def compile_scene(asset, density=1000.0):
    """The solids, joints and attachments of a compiled document."""
    try:
        return _Compiler(asset, density).run()
    except native.NativeError as exc:
        raise EngineError("validation", reason="scene_native") from exc
    except ValueError as exc:
        raise EngineError("validation", reason="scene_parts") from exc


def carried(parts, joint):
    """The inertia that a joint feels when the whole mechanism stands on what hangs on it, as a leg does."""
    poses, lines = [], []
    for i, p in enumerate(parts):
        pose = matrix(p.position, p.rotation)
        poses.append(pose if p.parent is None else poses[p.parent] @ pose)
        lines.append({i} if p.parent is None else lines[p.parent] | {i})
    mass = sum(p.mass for p, line in zip(parts, lines) if min(line) == min(lines[joint]))
    if parts[joint].kind == "slide":
        return mass
    axis, reach = np.array(parts[joint].axis), 0.0
    base = np.linalg.inv(poses[joint])
    for i, p in enumerate(parts):
        if joint in lines[i] and p.shape != "none":
            corners = np.array(p.hull) if p.hull else np.array(p.half) * (np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1)
            points = corners @ (base @ poses[i])[:3, :3].T + (base @ poses[i])[:3, 3]
            reach = max(reach, float(np.linalg.norm(np.cross(points, axis), axis=1).max()))
    return mass * reach**2


def build(parts, *, config=None, mass=1.0, friction=1.0, damping=0.0, extra=None):
    """A stopped native world with these parts, and their handles in the same order.

    `extra` holds further values of the native bodies by part, such as springs and wings.
    """
    world = native.Runtime(config or native.Config())
    handles, entities, level = [None] * len(parts), [None] * len(parts), {}
    for i, part in enumerate(parts):
        level[i] = 0 if part.parent is None else level[part.parent] + 1
    apart = {}
    for i, part in enumerate(parts):
        for k in part.apart:
            apart.setdefault(k, []).append(parts[i].name)
    for depth in range(max(level.values()) + 1):
        batch = [i for i in level if level[i] == depth]
        for i in batch:
            part, e = parts[i], native.Entity()
            e.instance, e.object = part.name, str(part.object)
            e.position, e.rotation, e.shape = part.position, part.rotation, part.shape
            if part.hull:
                e.hull = list(part.hull)
            elif part.shape != "none":
                e.size = part.half
            e.friction, e.restitution = min(10.0, part.friction * friction), part.restitution
            e.mass = min(1e5, max(0.001, part.mass * mass)) if part.mass else 0.0
            if part.parent is not None:
                e.parent = handles[part.parent]
            e.weld = part.kind == "weld"
            if part.joint:
                e.hinge, e.slide = part.kind == "hinge", part.kind == "slide"
                e.axis, e.lower, e.limit, e.angle, e.damping = part.axis, part.lower, part.upper, part.value, damping
            for name, value in (extra or {}).get(i, {}).items():
                setattr(e, name, value)
            entities[i] = e
        # A joint frame has no solid of its own. It is given one until its solids are there.
        edits = []
        for i in batch:
            if parts[i].joint:
                entities[i].shape, entities[i].mass = "box", 1.0
            edits.append(native.Edit(None, entities[i]))
        for i, handle in zip(batch, world.apply(world.snapshot().stamp, edits)):
            handles[i] = handle
    edits = []
    for i, part in enumerate(parts):
        changed = bool(part.joint or i in apart)
        if part.joint:
            entities[i].shape, entities[i].mass = "none", 0.0
        if i in apart:
            entities[i].exclude = apart[i]
        if changed:
            edits.append(native.Edit(handles[i], entities[i]))
    if edits:
        world.apply(world.snapshot().stamp, edits)
    return world, handles, entities
