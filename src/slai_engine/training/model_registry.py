"""Policy versions of a project: evidence, comparison and selection."""

import logging
from dataclasses import dataclass

from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.training import VersionRecord
from ..projects.records import Records
from ..simulation.tasks import environment_of
from ..utils.engine_errors import EngineError

log = logging.getLogger("sengine.training")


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
    def comparable(self):
        """Judged versions that answered the same question as the newest judged one.

        A result only ranks against results of the same scenario on the same seeds.
        """
        judged = [v for v in self.versions if measured(v, "policy", "fixed")]
        return tuple(v for v in judged if protocol(v) == protocol(judged[-1]))

    @property
    def best(self):
        """Highest measured success on the fixed seeds, then reward. Never the held-out seeds."""
        return max(self.comparable, default=None, key=lambda v: rank(measured(v, "policy", "fixed")))


def rank(evaluation):
    return evaluation.success, evaluation.reward


def measured(record, controller, split):
    return next((e for e in record.evaluations if (e.controller, e.split) == (controller, split)), None)


def protocol(record, split="fixed"):
    """What the policy was measured on: the scenario and the exact seeds in order."""
    found = measured(record, "policy", split)
    return found and (record.scenario, tuple(s.seed for s in found.scores))


def bound(record):
    """Whether every part of a record speaks of the same policy and scenario."""
    saved = record.checkpoint.policy
    return all(e.scenario == record.scenario and (e.policy is None or e.policy == saved) for e in record.evaluations)


class Registry:
    """Reads and writes `training/<model>/<version>.json`. Weights stay with the SLAI worker."""

    def __init__(self, root, project=None):
        self.root, self.project = root, project
        # A full record without a checkpoint identity, written before the weights are committed.
        self.intents = Records(root, "training/intents", VersionRecord)

    def records(self, model):
        return Records(self.root, f"training/{model.hex}", VersionRecord)

    def save(self, record):
        if not bound(record):
            raise EngineError("validation")
        return self.records(record.model).save(record.checkpoint.version, record)

    def _accepts(self, record, model, version):
        return (record.model.hex == model and record.checkpoint.version == version and bound(record)
                and self.project in (None, record.project))

    def load(self, model, version):
        """One version, only if it belongs to this project and to the environment as it is today."""
        record = self.records(model).load(version)
        if not self._accepts(record, model.hex, version):
            raise EngineError("asset")
        environment = environment_of(record.spec.parameters)
        if (record.checkpoint.schema_hash != environment.schema
                or record.scenario != scenario_hash(environment, record.spec.parameters)):
            raise EngineError("asset", reason="other_environment")
        return record

    def policies(self):
        folder = self.root / "training"
        out = []
        if folder.is_dir() and not folder.is_symlink():
            for path in sorted(folder.iterdir()):
                if not path.is_dir() or path.is_symlink() or len(path.name) != 32:
                    continue
                good, bad = Records(self.root, f"training/{path.name}", VersionRecord).all()
                rows = {k: v for k, v in good.items() if self._accepts(v, path.name, k)}
                bad += [k for k in good if k not in rows]
                rows = tuple(sorted(rows.values(), key=lambda v: (v.checkpoint.policy.step, v.checkpoint.created)))
                if rows:
                    out.append(Policy(rows[0].model, rows[-1].name, rows, tuple(bad)))
        return out

    def policy(self, model):
        found = next((p for p in self.policies() if p.model == model), None)
        if found is None:
            raise EngineError("reference")
        return found

    # ---- Interrupted saves ----

    @staticmethod
    def _intent(model, version):
        return f"{model.hex}-{version}"

    def intend(self, record):
        """Note a version before its weights are committed, so a crash in between loses nothing."""
        self.intents.save(self._intent(record.model, record.checkpoint.version), record)

    def settle(self, record):
        """Publish the evidence of committed weights and drop the note."""
        self.save(record)
        self.intents.remove(self._intent(record.model, record.checkpoint.version))
        return record

    def reconcile(self, worker):
        """Finish saves that a crash interrupted. Returns the recovered versions."""
        from ..api.contracts.requests import LearningStore

        done = []
        for name in self.intents.names():
            try:
                record = self.intents.load(name)
                version = record.checkpoint.version
                if name != self._intent(record.model, version) or self.project not in (None, record.project):
                    raise EngineError("asset")
            except EngineError:
                log.warning("the note of an interrupted save is damaged: %s", name)
                continue
            found = worker.call(LearningStore(op="learning.versions", model=record.model, versions=(version,)))
            saved = next(iter(found.checkpoints), None)
            if saved is not None and saved.policy == record.checkpoint.policy:
                self.settle(record.model_copy(update={"checkpoint": saved}))
                done.append((record.model, version))
            else:
                self.intents.remove(name)  # the weights were never committed
        return done


def compare(left, right):
    """Measured differences between two versions that were judged on the same seeds."""
    if left.scenario != right.scenario:
        raise EngineError("validation")
    out = {}
    for split in ("fixed", "held-out"):
        a, b = measured(left, "policy", split), measured(right, "policy", split)
        if a and b and protocol(left, split) == protocol(right, split):
            out[split] = {"success": b.success - a.success, "reward": b.reward - a.reward,
                          "distance": b.distance - a.distance, "episodes": len(a.scores)}
    return out
