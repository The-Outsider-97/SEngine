"""Experiment records of a project."""

import csv
import io
from dataclasses import dataclass

from ..domain.contracts.experiment import Experiment, ExperimentPackage
from ..projects.records import LIMIT, Records, sealed, unsealed
from ..training.dataset import build, judge, repeat, unpacked
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import atomic_write, regular_input


@dataclass(frozen=True)
class Reproduction:
    """How many recorded episodes a new simulation repeated."""

    total: int  # episodes of the experiment
    tried: int  # episodes whose actions were recorded
    exact: int
    equivalent: int  # another build: same decisions and ending, numbers inside the tolerance
    ending: int = 0  # recorded without a fingerprint of the trajectory: same score and final state

    def __bool__(self):
        return self.tried > 0 and self.exact + self.ending + self.equivalent == self.tried

    def __str__(self):
        out = f"{self.exact} of {self.total} episodes repeated exactly"
        if self.ending:
            out += f", {self.ending} with the same final state (their trajectory was not recorded)"
        if self.equivalent:
            out += f", {self.equivalent} within tolerance on another build"
        if self.tried < self.total:
            out += f". The other {self.total - self.tried} were recorded without actions"
        return out


class Evidence:
    """Reads and writes `experiments/<id>.json`."""

    def __init__(self, root):
        self.records = Records(root, "experiments", Experiment)

    def save(self, experiment):
        return self.records.save(experiment.id.hex, experiment)

    def all(self):
        good, bad = self.records.all()
        return sorted(good.values(), key=lambda e: e.created), bad

    @staticmethod
    def reproduce(experiment):
        """Repeat every recorded episode now. False means this build computes other physics."""
        same = experiment.build is None or experiment.build == build()
        rows = [(g.parameters, s, unpacked(t)) for g in experiment.groups for s, t in zip(g.scores, g.tracks)]
        if not rows:
            first = experiment.groups[0]
            rows = [(first.parameters, first.scores[0], experiment.replay)]
        found = [judge(s, repeat(p, s.seed, a), same) for p, s, a in rows]
        return Reproduction(experiment.episodes, len(rows), found.count("exact"),
                            found.count("equivalent"), found.count("ending"))


PACKAGE = LIMIT + 4 * 1024**2  # an experiment and its environment


def table(experiment):
    """One row for each measured episode."""
    names = [n for n in type(experiment.spec.parameters).model_fields if n != "task"]
    text = io.StringIO(newline="")
    out = csv.writer(text, lineterminator="\n")
    out.writerow(["group", "controller", "provider", *names, "seed", "outcome", "success", "reward", "decisions",
                  "distance", "final_state_sha256", "trajectory_sha256"])
    for g in experiment.groups:
        for s in g.scores:
            out.writerow([g.label, g.controller, g.provider, *(getattr(g.parameters, n) for n in names), s.seed, s.outcome,
                          int(s.success), s.reward, s.decisions, s.distance, s.digest, s.trajectory or ""])
    return text.getvalue().encode()


def export(experiment, environments, path):
    """Write the episodes as a table (`.csv`), or everything another project needs to repeat them."""
    if path.suffix.lower() == ".csv":
        data = table(experiment)
    else:
        first = experiment.spec.parameters
        data = sealed(ExperimentPackage(experiment=experiment, environment=environments.get(
            first.environment) if first.task == "authored" else None))
    atomic_write(path, data)


def packaged(path):
    """Whether a file claims to hold an experiment. Anything else is left to its own reader."""
    with regular_input(path, limit=PACKAGE) as (stream, _):
        return b'"experiment":{' in stream.read(PACKAGE + 1)[86:]


def bring(root, environments, path):
    """Add an exported experiment, after this build has repeated its episodes.

    Returns the experiment and the reproduction. One that cannot be repeated is refused.
    """
    with regular_input(path, limit=PACKAGE) as (stream, _):
        package = unsealed(ExperimentPackage, stream.read(PACKAGE + 1))
    evidence, experiment = Evidence(root), package.experiment
    if experiment.id.hex in evidence.records.names():
        raise EngineError("conflict", reason="protected")
    if package.environment is not None:
        environments.keep(package.environment)
    found = evidence.reproduce(experiment)
    if not found:
        raise EngineError("asset", reason="not_repeated")
    evidence.save(experiment)
    return experiment, found
