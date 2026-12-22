"""Inverse kinematics on the joints of a rig: bring one object to a point, inside every limit."""

import numpy as np

ROUNDS = 80
CLOSE = 1e-5  # metres
DAMPING = 0.02


def chain(info, rig, oid):
    """Joints that move the origin of an object, nearest first. A turning joint does not move its own origin."""
    joints = {j.object: j for j in (rig.joints if rig else ()) if j.kind != "fixed" and j.lower < j.upper}
    parents = {o.id: o.parent for o in info.objects}
    out, at = [], oid
    while at is not None:
        joint = joints.get(at)
        if joint is not None and (at != oid or joint.kind == "prismatic"):
            out.append(joint)
        at = parents[at]
    return tuple(out)


def reach(player, time, values, joints, oid, target):
    """Joint values that bring the origin of `oid` closest to `target` (world, metres).

    Returns (values, miss in metres). Damped least squares: near a stretched arm it slows down
    where a plain inverse would jump. A joint at its limit is left out until it can move back.
    """
    target = np.asarray(target, float)
    row = player.nodes[oid]
    now = {j.object: float(values[j.object]) for j in joints}

    def look(state):
        world, _, _ = player.evaluate(time, state)
        return world, target - world[row][:3, 3]

    world, gap = look(now)
    best, miss = dict(now), float(np.linalg.norm(gap))
    size = max(miss, *(float(np.linalg.norm(world[row][:3, 3] - world[player.nodes[j.object]][:3, 3])) for j in joints), 0.01)
    for _ in range(ROUNDS):
        if miss < CLOSE:
            break
        columns = []
        for j in joints:
            frame = world[player.nodes[j.object]]
            axis = frame[:3, :3] @ (np.array(j.axis) / np.linalg.norm(j.axis))
            if j.kind == "revolute":
                axis = axis / np.linalg.norm(axis)
                columns.append(np.cross(axis, world[row][:3, 3] - frame[:3, 3]))
            else:
                columns.append(axis * player.unit)
        # Each joint is scaled to what it can do, so sliders and hinges weigh alike.
        reachable = np.array([max(np.linalg.norm(c), 1e-9) for c in columns])
        step_gap = gap * min(1.0, 0.25 * size / max(np.linalg.norm(gap), 1e-12))
        free = np.ones(len(joints), bool)
        move = np.zeros(len(joints))
        for _ in joints:
            matrix = np.where(free, np.array(columns).T / reachable, 0.0)
            move = matrix.T @ np.linalg.solve(matrix @ matrix.T + DAMPING**2 * np.eye(3), step_gap) / reachable
            stuck = [i for i, j in enumerate(joints) if free[i] and (
                now[j.object] <= j.lower and move[i] < 0 or now[j.object] >= j.upper and move[i] > 0)]
            if not stuck:
                break
            free[stuck] = False
        fraction = 1.0
        for _ in range(8):  # shorter steps until one helps
            trial = {j.object: float(np.clip(now[j.object] + fraction * m, j.lower, j.upper)) for j, m in zip(joints, move)}
            world_, gap_ = look(trial)
            if np.linalg.norm(gap_) < miss - 1e-9:
                break
            fraction /= 2
        else:
            break
        now, world, gap = trial, world_, gap_
        best, miss = dict(now), float(np.linalg.norm(gap))
    return best, miss
