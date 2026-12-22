"""Policy versions of a project: evidence, comparison and selection."""

from dataclasses import dataclass

from ..domain.contracts.training import VersionRecord
from ..projects.records import Records
from ..utils.engine_errors import EngineError


@dataclass(frozen=True)
class Policy:
    """One trained policy with its saved versions, oldest first."""

    model: object
    name: str
    versions: tuple
    damaged: tuple

    @property
    def latest(self):
        return self.versions[-1]

    @property
    def best(self):
        """Highest measured success on the fixed seeds, then reward. Never the held-out seeds."""
        judged = [v for v in self.versions if measured(v, "policy", "fixed")]
        return max(judged, default=None, key=lambda v: rank(measured(v, "policy", "fixed")))


def rank(evaluation):
    return evaluation.success, evaluation.reward


def measured(record, controller, split):
    return next((e for e in record.evaluations if (e.controller, e.split) == (controller, split)), None)


class Registry:
    """Reads and writes `training/<model>/<version>.json`. Weights stay with the SLAI worker."""

    def __init__(self, root):
        self.root = root

    def records(self, model):
        return Records(self.root, f"training/{model.hex}", VersionRecord)

    def save(self, record):
        return self.records(record.model).save(record.checkpoint.version, record)

    def policies(self):
        folder = self.root / "training"
        out = []
        if folder.is_dir() and not folder.is_symlink():
            for path in sorted(folder.iterdir()):
                if not path.is_dir() or path.is_symlink() or len(path.name) != 32:
                    continue
                good, bad = Records(self.root, f"training/{path.name}", VersionRecord).all()
                rows = tuple(sorted((v for k, v in good.items() if v.model.hex == path.name
                                     and v.checkpoint.version == k),
                                    key=lambda v: (v.checkpoint.policy.step, v.checkpoint.created)))
                if rows:
                    out.append(Policy(rows[0].model, rows[-1].name, rows, tuple(bad)))
        return out

    def policy(self, model):
        found = next((p for p in self.policies() if p.model == model), None)
        if found is None:
            raise EngineError("reference")
        return found


def compare(left, right):
    """Measured differences between two versions that were judged on the same seeds."""
    if left.scenario != right.scenario:
        raise EngineError("validation")
    out = {}
    for split in ("fixed", "held-out"):
        a, b = measured(left, "policy", split), measured(right, "policy", split)
        if a and b and [s.seed for s in a.scores] == [s.seed for s in b.scores]:
            out[split] = {"success": b.success - a.success, "reward": b.reward - a.reward,
                          "distance": b.distance - a.distance, "episodes": len(a.scores)}
    return out
