"""Policy versions of a project: evidence, comparison and selection."""

import logging
import math
from dataclasses import dataclass

from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.training import SeedRange, VersionRecord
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


def trained(record):
    """The training episodes behind a version, as ranges of environment seeds.

    A record from before these were written down names them through its learner, as far as its own
    job goes. What such a version grew from is not in the record.
    """
    if record.trained is not None:
        return record.trained
    count = record.checkpoint.policy.episodes
    return (SeedRange(first=record.spec.seeds(0, count).start, count=count),) if count else ()


def extended(ranges, seeds):
    """`ranges` with the episodes `seeds` after them."""
    if ranges and ranges[-1].stop == seeds.start:
        return *ranges[:-1], SeedRange(first=ranges[-1].first, count=ranges[-1].count + len(seeds))
    return *ranges, SeedRange(first=seeds.start, count=len(seeds))


def meet(left, right):
    """Whether two sets of seed ranges have an episode in common."""
    return any(a.first < b.stop and b.first < a.stop for a in left for b in right)


def leaked(record):
    """Whether a policy is judged on an episode that it learned from."""
    ranges = trained(record)
    return any(r.first <= s.seed < r.stop for e in record.evaluations if e.controller == "policy" for s in e.scores
               for r in ranges)


class Registry:
    """Reads and writes `training/<model>/<version>.json`. Weights stay with the SLAI worker."""

    def __init__(self, root, project=None):
        self.root, self.project = root, project
        # A full record without a checkpoint identity, written before the weights are committed.
        self.intents = Records(root, "training/intents", VersionRecord)

    def records(self, model):
        return Records(self.root, f"training/{model.hex}", VersionRecord)

    def save(self, record):
        if not bound(record) or leaked(record):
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


# Two-sided 95 % points of Student's t for 1 to 9 degrees of freedom.
STUDENT = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262)
REPEATS = len(STUDENT) + 1  # most independent runs of one question


@dataclass(frozen=True)
class Repeats:
    """The same training from different seeds. One lucky run says little, the spread says how much."""

    versions: tuple  # the best version of each run, chosen on the fixed seeds
    success: tuple  # (mean, low, high) over the runs on held-out seeds
    reward: tuple

    def __str__(self):
        (s, a, b), (r, c, d) = self.success, self.reward
        return (f"{len(self.versions)} runs from different seeds, held-out: {s:.0%} success ({max(0, a):.0%} to "
                f"{min(1, b):.0%}), reward {r:.2f} ({c:.2f} to {d:.2f}), 95 % intervals of the mean")


def spread(values):
    n, mean = len(values), sum(values) / len(values)
    half = STUDENT[n - 2] * math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
    return mean, mean - half, mean + half


def across(policies):
    """Summarise runs that differ in nothing but the seed of the learner."""
    best = [p.best for p in policies]
    if not 2 <= len(best) <= REPEATS or None in best:
        raise EngineError("validation")
    asked = [(v.scenario, v.spec.budget, v.spec.learner.model_copy(update={"seed": 0}), protocol(v, "held-out")) for v in best]
    if any(a != asked[0] for a in asked) or asked[0][3] is None or len({v.spec.learner.seed for v in best}) != len(best):
        raise EngineError("validation")
    if any(meet(trained(a), trained(b)) for i, a in enumerate(best) for b in best[:i]):
        raise EngineError("validation", reason="same_episodes")  # seeds 1 and 901 name the same training episodes
    held = [measured(v, "policy", "held-out") for v in best]
    return Repeats(tuple(v.checkpoint.version for v in best), spread([e.success for e in held]),
                   spread([e.reward for e in held]))
