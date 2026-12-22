"""Experiment records of a project."""

from ..domain.contracts.experiment import Experiment
from ..projects.records import Records
from ..training.dataset import verify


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
        """Repeat the recorded first episode now. False means this build computes other physics."""
        first = experiment.groups[0]
        return verify(first.parameters, first.scores[0].seed, experiment.replay, first.scores[0].digest)
