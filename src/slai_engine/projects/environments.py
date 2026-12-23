"""User-defined environments of a project.

`environments/<id>.json` holds what the user edits. `environments/compiled/<key>.json` holds the
frozen environments that results refer to. Those are never changed, only removed when unused.
"""

import logging
import math
from uuid import UUID, uuid4

from ..domain.contracts.authored import SAMPLES, Compiled, Definition, Follow, JointGoal, Motor, ReachGoal, Thruster
from ..domain.contracts.world import metres
from ..rigging.animation import Player, clip_of
from ..simulation.authored import register
from ..simulation.scene import DIGITS, build, compile_scene
from ..utils.engine_errors import EngineError
from .records import Records

log = logging.getLogger("sengine.environments")
DEFINITIONS, COMPILED = 64, 64
PROBLEMS = {
    "unknown joint": "environment_joint", "goal outside the joint limits": "environment_range",
    "the object does not move": "environment_still", "the object has no solid": "environment_solid",
    "a thruster needs a moving solid": "environment_thruster",
    "a wing needs a moving solid": "environment_wing", "a move needs a clip": "environment_move",
}


GRAVITY = 9.81


def strength(parts, *joints):
    """For each joint, an effort that holds what hangs on it and leaves room to move it."""
    world, handles, _ = build(parts)
    world.start()
    snap = world.snapshot()
    inertia = {h.slot: row[3] for h, row in zip(snap.ids(), snap.joints().tolist())}
    out = []
    for i in joints:
        load = inertia[handles[i].slot]
        mass = sum(q.mass for k, q in enumerate(parts) if i in _above(parts, k))
        # No mass distribution pulls harder on a joint than g * sqrt(mass * inertia).
        weight = GRAVITY * (math.sqrt(mass * load) if parts[i].kind == "hinge" else mass)
        out.append(float(f"{min(1e5, max(1.0, 2 * weight + 10 * load)):.3g}"))
    return out


def draft(asset, name):
    """A complete first definition for a scene, to be changed by the user.

    Every joint gets a motor that is strong enough to hold what hangs on it. The goal is a position
    of the first joint. A scene without joints gets forces on its first free body instead.
    """
    scene = compile_scene(asset)
    parts = scene.parts
    values = dict(id=uuid4(), name=name, document=asset.info.document, grip=True)
    joints = [i for i, p in enumerate(parts) if p.joint][:12]
    if joints:
        motors = []
        for i, effort in zip(joints, strength(parts, *joints)):
            step = min(0.1, (parts[i].upper - parts[i].lower) / 30)
            motors.append(Motor(joint=parts[i].object, step=round(step, 4) or step, lead=min(20.0, 5 * step), effort=effort))
        first = parts[joints[0]]
        # Targets lie on the side with more room and away from the start, so holding still never wins.
        room = max(first.upper - first.value, first.lower - first.value, key=abs)
        low, high = sorted((first.value + 0.3 * room, first.value + 0.9 * room))
        return Definition(**values, motors=tuple(motors), tolerance=min(10.0, max(0.001, 0.05 * abs(room))),
                          goal=JointGoal(joint=first.object, lower=low, upper=high))
    body = next((p for p in parts if p.kind == "free"), None)
    if body is None:
        raise EngineError("validation", reason="environment_still_scene")
    mount = scene.mount(body.object)
    size = 2 * max(body.half)
    center = tuple(a + b for a, b in zip(body.position, mount.position))
    push = body.mass * (GRAVITY * body.friction + 4 * size + 1)
    if not any(p.kind == "static" for p in parts):
        values["gravity"] = 0.0  # nothing would catch the body
    return Definition(**values, thrusters=(Thruster(body=body.object, force=float(f"{min(1e4, push):.3g}")),),
                      tolerance=min(10.0, max(0.001, size / 5)),
                      goal=ReachGoal(object=body.object, center=center, half=(2 * size, 2 * size, 0.0), clear=size / 2))


def _above(parts, i):
    while i is not None:
        yield i
        i = parts[i].parent


def followed(asset, identity, definition, scene, whole=True):
    """A clip as values for each tick, for the joints that nothing of the definition drives.

    With `whole` every such joint has values, otherwise only those that the clip moves.
    """
    info = asset.info
    clip = clip_of(info.rig, identity)
    if clip is None:
        raise EngineError("reference", reason="environment_clip")
    count = max(1, round(clip.duration * definition.rate))
    if count > SAMPLES:
        raise EngineError("capability", reason="environment_clip_length")
    driven = {x.joint for x in (*definition.motors, *definition.passive)}
    moved = {t.object for t in clip.tracks if t.property == "joint"}
    slides = {j.object for j in info.rig.joints if j.kind == "prismatic"}
    worlds = {s.id: s.world_si for s in asset.index.surfaces}
    player = Player(info, clip=clip)
    poses = [player.evaluate(k * clip.duration / count)[2] for k in range(count)]
    out = []
    for i, part in enumerate(scene.parts):
        if not part.joint or part.object in driven or not whole and part.object not in moved:
            continue
        values = (part.value,)
        if part.object in moved:
            x, y, z = worlds[part.object][0], worlds[part.object][4], worlds[part.object][8]
            unit = metres(1, info.unit) * math.sqrt(x * x + y * y + z * z) if part.object in slides else 1.0
            values = tuple(min(part.upper, max(part.lower, round(p[part.object] * unit, DIGITS))) for p in poses)
        out.append(Follow(part=i, values=values))
    return tuple(out)


def assemble(asset, definition, scene=None):
    """A definition frozen with the scene it was written for, checked by building it once.

    `scene` is the compiled scene of the same asset and density, when the caller already has it.
    """
    if asset.info.document != definition.document:
        raise EngineError("reference")
    scene = scene or compile_scene(asset, definition.density)
    follow = followed(asset, definition.clip, definition, scene) if definition.clip else ()
    moves = tuple(followed(asset, m.clip, definition, scene, whole=False) for m in definition.moves)
    try:
        compiled = Compiled(definition=definition, scene=scene, follow=follow, moves=moves)
        compiled.key  # also checks the size
    except EngineError as exc:
        raise EngineError("capability", reason="environment_size") from exc
    except ValueError as exc:
        text = str(exc)
        raise EngineError("validation", reason=next(
            (reason for phrase, reason in PROBLEMS.items() if phrase in text), "environment_rules")) from exc
    kind = register(compiled)
    task = kind(compiled.parameters())
    for seed in range(3):
        task.reset(seed)  # targets exist and the physics engine accepts the scene
        task.step(0)
    return compiled, kind


def alike(compiled, other):
    """Whether two frozen environments differ in nothing but the revision of their scene.

    An edit that was undone, or another colour, changes no solid. What was trained in one fits the other.
    """
    here, there = compiled.scene, other.scene
    return other == compiled.model_copy(update={"scene": here.model_copy(
        update={"revision": there.revision, "sha256": there.sha256})})


class Environments:
    """Reads, writes and holds them. While this object lives, its environments can be used."""

    def __init__(self, root):
        self.definitions = Records(root, "environments", Definition)
        self.compiled = Records(root, "environments/compiled", Compiled)
        self.held, self.damaged = {}, []
        for name in self.compiled.names():
            try:
                found = self.compiled.load(name)
                if found.key != name:
                    raise EngineError("asset", reason="digest_mismatch")
                self.held[name] = register(found)
            except EngineError as exc:
                self.damaged.append(name)
                log.warning("environment %s cannot be used: %s", name[:16], exc)

    def list(self):
        """Definitions by name, and the names of damaged files."""
        good, bad = self.definitions.all()
        rows = [d for name, d in good.items() if d.id.hex == name]
        return sorted(rows, key=lambda d: (d.name.lower(), d.id.hex)), bad + [n for n, d in good.items() if d.id.hex != n]

    def load(self, identity: UUID):
        return self.definitions.load(identity.hex)

    def save(self, definition):
        names = self.definitions.names()
        if definition.id.hex not in names and len(names) >= DEFINITIONS:
            raise EngineError("capability", reason="environment_quota")
        return self.definitions.save(definition.id.hex, definition)

    def remove(self, identity: UUID):
        """Delete a definition. Frozen environments and the results that use them stay."""
        self.definitions.remove(identity.hex)

    def keep(self, compiled):
        """Store a frozen environment, so that results can refer to it."""
        if compiled.key not in self.held:
            if len(self.held) >= COMPILED:
                raise EngineError("capability", reason="environment_quota")
            kind = register(compiled)
            self.compiled.save(compiled.key, compiled)
            self.held[compiled.key] = kind
        return compiled

    def freeze(self, asset, definition):
        """Compile, check and store."""
        compiled, kind = assemble(asset, definition)
        self.keep(compiled)
        return compiled

    def get(self, key):
        if key not in self.held:
            raise EngineError("reference", reason="environment_missing")
        return self.held[key].plan.compiled

    def all(self):
        return [kind.plan.compiled for kind in self.held.values()]

    def tidy(self, used):
        """Delete frozen environments that no result names. Returns their keys."""
        gone = [key for key in self.held if key not in used]
        for key in gone:
            self.compiled.remove(key)
            del self.held[key]
        return gone
