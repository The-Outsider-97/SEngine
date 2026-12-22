"""Makes a SEngine project from the rigged Fluff Creature: a physical rig, two clips and two tasks.

python build_project.py --project DIR --model FILE --slai-root DIR --worker-python FILE --key-file FILE

Run it with the Python of the SEngine editor. It needs SEngine with clips in tasks. It refuses to touch a project that already exists.
"""

import argparse
import math
from pathlib import Path
from uuid import uuid4

from slai_engine.api.endpoints.documents import Documents
from slai_engine.bootstrap import make_worker
from slai_engine.domain.contracts.asset import (
    Add, Animate, Collider, Component, EditMaterial, Material, Reparent, SetComponent,
)
from slai_engine.domain.contracts.authored import Definition, Event, EventsGoal, Motor, Range, ReachGoal, Start
from slai_engine.domain.contracts.behavior import Binding, Bindings
from slai_engine.domain.contracts.rig import Clip, Joint, Keyframe, Rig, Track
from slai_engine.games.game_project import GameProject
from slai_engine.projects.environments import Environments, strength
from slai_engine.projects.project_manager import Project
from slai_engine.settings import load_settings
from slai_engine.simulation.scene import compile_scene
from slai_engine.training.dataset import baseline
from slai_engine.domain.contracts.training import FIXED_SEEDS

SOLID = {"Fur": "convex", "Arm": "convex", "Foot": "convex", "Membrane": "convex", "Stalk": "convex",
         "Bulb": "sphere", "Lid": "convex"}
# A joint that carries another joint needs a solid of its own: a 2 cm ball inside the body.
HUB = Component(collider=Collider(type="sphere", size=(0.02, 0.02, 0.02), center=(0.0, 0.0, 0.0)))
MIDDLE = 262  # mm, height of the centre of the body
DENSITY = 70.0  # kg/m³, so that the creature weighs 2.5 kg
LIMBS = [f"{part}_{side}" for part in ("Arm", "WingFore", "WingHind", "Foot", "Antenna") for side in "LR"]


def at(z=0.0):
    """Millimetres, the unit of the model."""
    return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, float(z), 0.0, 0.0, 0.0, 1.0)


def keys(oid, *points):
    return Track(object=oid, property="joint", keys=tuple(Keyframe(time=float(t), value=(float(v),)) for t, v in points))


def show(ids):
    """Four seconds: take off, wave with the left arm, blink and land."""
    deg = math.radians
    flap = [(0, deg(-20)), *((0.5 + 0.25 * i, deg(40 if i % 2 else -25)) for i in range(13)), (4, deg(-20))]
    wings = [n for n in LIMBS if n.startswith("Wing")]
    return Clip(id=uuid4(), name="Take off, wave and land", duration=4.0, tracks=(
        keys(ids["Body"], (0, -9), (0.5, -9), (1.5, 450), (2.75, 450), (3.6, -9), (4, -9)),
        *(keys(ids[n], *flap) for n in wings),
        keys(ids["Arm_L"], (0, 0), (1.5, 0), (1.8, deg(80)), (2.05, deg(40)), (2.3, deg(80)), (2.7, 0)),
        keys(ids["Arm_R"], (0, 0), (1.0, deg(-30)), (2.75, deg(-30)), (3.5, 0)),
        *(keys(ids[f"Foot_{s}"], (0, 0), (0.5, 0), (1.0, deg(-30)), (2.75, deg(-30)), (3.4, 0)) for s in "LR"),
        *(keys(ids[f"Antenna_{s}"], (0, 0), (1.0, deg(-15)), (1.75, deg(10)), (2.75, deg(12)), (3.5, 0)) for s in "LR"),
        keys(ids["Eyelid"], (0, 0), (1.85, 0), (2.1, deg(180)), (2.35, deg(180)), (2.6, 0))))


def hover(ids):
    """Two seconds that repeat while a task runs: wings flap, feet dangle, antennas sway."""
    deg = math.radians
    flap = [(0.25 * i, deg(40 if i % 2 else -25)) for i in range(9)]

    def sway(middle, size):
        return [(0, deg(middle)), (0.5, deg(middle + size)), (1.5, deg(middle - size)), (2, deg(middle))]

    return Clip(id=uuid4(), name="Hover", duration=2.0, tracks=(
        *(keys(ids[n], *flap) for n in LIMBS if n.startswith("Wing")),
        *(keys(ids[f"Foot_{s}"], *sway(-15, way)) for s, way in (("L", 10), ("R", -10))),
        *(keys(ids[f"Antenna_{s}"], *sway(0, 8)) for s in "LR"),
        *(keys(ids[f"Arm_{s}"], *sway(-10, way)) for s, way in (("L", 8), ("R", -8)))))


def rig(documents, model):
    """The model with a floor, colliders, three flying joints and the new clip, as one edit."""
    handle = documents.copy(model.read_bytes(), "Fluff Creature", approved=True)
    info = documents.inspect(handle)
    ids = {o.name: o.id for o in info.objects if o.kind == "group"}
    ids.update({n: uuid4() for n in ("Floor", "Fly back and forth", "Fly sideways")})
    green = Material(id=uuid4(), name="Floor", base_color=(0.2, 0.34, 0.24, 1.0), metallic=0.0, roughness=0.9,
                     emissive=(0.0, 0.0, 0.0))
    clip = show(ids)
    fly = [Joint(object=ids[n], kind="prismatic", axis=axis, lower=low, upper=high) for n, axis, low, high in (
        ("Fly back and forth", (0.0, 1.0, 0.0), -800.0, 800.0), ("Fly sideways", (1.0, 0.0, 0.0), -800.0, 800.0),
        ("Body", (0.0, 0.0, 1.0), -50.0, 1000.0))]
    handle = documents.edit(handle, [
        EditMaterial(op="material", value=green),
        # The floor has to come before the joints: SEngine 0.1.0.dev2 mixes up which parts may touch otherwise.
        Add(op="add", id=ids["Floor"], name="Floor", shape="box", size=(3.0, 3.0, 0.05), transform=at(-30),
            material=green.id, component=Component(collider=Collider(type="box"))),
        Add(op="add", id=ids["Fly back and forth"], name="Fly back and forth", shape="group", transform=at(MIDDLE),
            component=HUB),
        Add(op="add", id=ids["Fly sideways"], name="Fly sideways", parent=ids["Fly back and forth"], shape="group",
            transform=at(), component=HUB),
        Reparent(op="reparent", id=ids["Creature"], value=ids["Fly sideways"]),
        *(SetComponent(op="component", id=o.id, value=Component(collider=Collider(type=SOLID[o.name])))
          for o in info.objects if o.kind != "group" and o.name in SOLID),
        Animate(op="animate", value=Rig(joints=(*fly, *info.rig.joints), clips=(clip, hover(ids), *info.rig.clips), active=clip.id)),
    ], approved=True)
    asset = documents.compile(handle)[0]
    documents.save(handle, "Fluff Creature.sgeo", approved=True)
    return asset, ids


def tasks(asset, ids):
    """The two tasks, each with its keys for the Game tab."""
    scene = compile_scene(asset, DENSITY)
    joints = [n for n, oid in ids.items() if scene.joint(oid) is not None]
    effort = dict(zip(joints, strength(scene.parts, *(scene.joint(ids[n]) for n in joints))))

    def motor(name, step):
        return Motor(joint=ids[name], step=step, lead=5 * step, effort=effort[name])

    def within(name, lower, upper):
        return Range(joint=ids[name], lower=lower, upper=upper)

    idle = next(c.id for c in asset.info.rig.clips if c.name == "Hover")
    fly = Definition(
        id=uuid4(), name="Fly to the target", document=asset.info.document,
        motors=(motor("Fly sideways", 0.06), motor("Fly back and forth", 0.06), motor("Body", 0.06)),
        goal=ReachGoal(object=ids["Body"], center=(0.0, 0.0, 0.75), half=(0.8, 0.8, 0.5), reachable=True, clear=0.3),
        clip=idle, start=Start(joints=0.3), density=DENSITY, tolerance=0.08, dwell=3, horizon=80)
    stages = (("Take off", within("Body", 0.25, 1.1)),
              ("Left arm up", within("Arm_L", 1.0, 1.7)), ("Right arm up", within("Arm_R", 1.0, 1.7)),
              ("Eye closed", within("Eyelid", 2.4, 3.3)), ("Eye open again", within("Eyelid", -0.2, 0.6)))
    wink = Definition(
        id=uuid4(), name="Take off, wave and wink", document=asset.info.document,
        motors=(motor("Body", 0.06), motor("Arm_L", 0.15), motor("Arm_R", 0.15), motor("Eyelid", 0.3)), goal=EventsGoal(),
        clip=idle,
        events=tuple(Event(name=name, when=when, after=i - 1 if i else None, ends="won" if i == len(stages) - 1 else "")
                     for i, (name, when) in enumerate(stages)),
        start=Start(joints=0.15), density=DENSITY, horizon=120)
    return ((fly, ("Right", "Left", "Up", "Down", "W", "S")),
            (wink, ("Up", "Down", *"QAWSED")))


def put(root, project, asset, made):
    """Save the tasks with their keys, and try each with the comparison controllers."""
    store, game = Environments(root), GameProject(root, project.manifest.project)
    for definition, letters in made:
        store.save(definition)
        compiled = store.freeze(asset, definition)
        actions = [a.name for a in store.held[compiled.key].environment.actions]
        game.bind(Bindings(task=compiled.task, keys=tuple(
            Binding(key=k, action=a) for k, a in zip((*letters, "X"), (*actions[1:], "hold"), strict=True))))
        tried = [baseline(compiled.parameters(), who, "fixed", FIXED_SEEDS[:12]).success for who in ("reference", "random")]
        print(f"{definition.name}: id {definition.id}, reference {tried[0]:.0%}, random {tried[1]:.0%}")


def main():
    out = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("project", "model", "slai-root", "worker-python", "key-file"):
        out.add_argument("--" + flag, type=Path, required=True)
    args = out.parse_args()
    root = args.project.absolute()
    project = Project.create(root)
    try:
        documents = Documents(make_worker(project, load_settings(project=root), args.slai_root, args.worker_python,
                                          None, args.key_file, edit_documents=True))
        try:
            asset, ids = rig(documents, args.model)
        finally:
            documents.close()
        put(root, project, asset, tasks(asset, ids))
        print(*compile_scene(asset, DENSITY).notes)
    finally:
        project.close()


if __name__ == "__main__":
    main()
