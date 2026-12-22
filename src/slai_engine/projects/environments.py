"""User-defined environments of a project.

`environments/<id>.json` holds what the user edits. `environments/compiled/<key>.json` holds the
frozen environments that results refer to. Those are never changed, only removed when unused.
"""

import logging
from uuid import UUID

from ..domain.contracts.authored import Compiled, Definition
from ..simulation.authored import register
from ..simulation.scene import compile_scene
from ..utils.engine_errors import EngineError
from .records import Records

log = logging.getLogger("sengine.environments")
DEFINITIONS, COMPILED = 64, 64
PROBLEMS = {
    "unknown joint": "environment_joint", "goal outside the joint limits": "environment_range",
    "the object does not move": "environment_still", "the object has no solid": "environment_solid",
    "a thruster needs a moving solid": "environment_thruster",
}


def assemble(asset, definition):
    """A definition frozen with the scene it was written for, checked by building it once."""
    if asset.info.document != definition.document:
        raise EngineError("reference")
    scene = compile_scene(asset, definition.density)
    try:
        compiled = Compiled(definition=definition, scene=scene)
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
