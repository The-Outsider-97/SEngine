"""Which object a click means. Pure functions over the document description."""


def chain(info, oid):
    """The object and its ancestors, nearest first."""
    parents = {o.id: o.parent for o in info.objects}
    out = []
    while oid is not None and oid in parents:
        out.append(oid)
        oid = parents[oid]
    return out


def assembly(info, oid):
    """The top-level part under the scene root."""
    line = chain(info, oid)
    return line[-2] if len(line) > 1 else line[-1]


def resolve(info, oid, current, workspace, exact=False):
    """Pick the whole part first. Clicking inside the selection goes one level deeper."""
    if oid is None or exact:
        return oid
    line = chain(info, oid)
    if workspace == "rigging":
        joints = {j.object for j in info.rig.joints} if info.rig else set()
        return next((o for o in line if o in joints), oid)
    if workspace == "simulation":
        objects = {o.id: o for o in info.objects}
        for o in line:
            c = objects[o].component
            if c and c.body:
                return o
    if len(current) == 1 and current[0] in line and current[0] != line[-1]:
        at = line.index(current[0])
        return line[max(0, at - 1)]
    return assembly(info, oid)


def ground(origin, direction, height=0.0):
    """Where a ray meets the ground plane, or None."""
    if abs(direction[2]) < 1e-6:
        return None
    t = (height - origin[2]) / direction[2]
    return tuple(map(float, origin + direction * t)) if 0 < t < 1000 else None
