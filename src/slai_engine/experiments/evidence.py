"""Experiment records of a project."""

from dataclasses import dataclass

from ..domain.contracts.experiment import Experiment
from ..projects.records import Records
from ..training.dataset import build, judge, repeat, unpacked


@dataclass(frozen=True)
class Reproduction:
    """How many recorded episodes a new simulation repeated."""

    total: int  # episodes of the experiment
    tried: int  # episodes whose actions were recorded
    exact: int
    equivalent: int  # another build: same decisions and ending, numbers inside the tolerance

    def __bool__(self):
        return self.tried > 0 and self.exact + self.equivalent == self.tried

    def __str__(self):
        out = f"{self.exact} of {self.total} episodes repeated exactly"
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
        return Reproduction(experiment.episodes, len(rows), found.count("exact"), found.count("equivalent"))
