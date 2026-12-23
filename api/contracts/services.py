"""The closed list of worker operations: who answers, under which authority and in which session.

The host refuses what is not listed for its session, and the worker checks the same list again.
A listed operation still needs its capability, which the worker proves by using it at start.
"""

from dataclasses import dataclass

from .requests import (
    Analysis, Control, Distance, Document, EnvironmentPart, LearningExport, LearningImport, LearningRestore, LearningSave,
    LearningStart, LearningStatus, LearningStep, LearningStore, Open, Rollout, Sampling, Study,
)
from .responses import (
    AnalysisResult, Authorised, Decisions, DocumentResult, EnvironmentState, Health, LearnerState, Measurement, Package, Prediction,
    Saved, Stored, StudyResult,
)

VERSION = 1
READ, EDIT, LAB, TRAIN = "read", "edit", "lab", "train"  # how the host started the worker process
EVERY, LABS = frozenset((READ, EDIT, LAB, TRAIN)), frozenset((LAB, TRAIN))
GATE = "Governance decision for this exact request"
GRANT = GATE + ", and the signed grant of this job"
BASE = ("cryptography", "jsonschema", "numpy", "psutil")
NATIVE = (*BASE, "mujoco")
LEARN = (*NATIVE, "torch", "opencv-python-headless", "gymnasium")


@dataclass(frozen=True)
class Service:
    operation: str
    capability: str  # the probe that must have succeeded
    provider: str
    request: type
    reply: type
    sessions: frozenset
    authority: str
    needs: tuple = BASE
    seconds: float | None = None  # its own limit, or the configured one
    platforms: tuple = ("linux", "win32")

    def describe(self):
        return dict(operation=self.operation, capability=self.capability, provider=self.provider,
                    request=self.request.__name__, reply=self.reply.__name__, sessions=sorted(self.sessions),
                    authority=self.authority, needs=list(self.needs), seconds=self.seconds,
                    platforms=list(self.platforms))


def listed(*rows):
    return {row.operation: row for row in rows}


SERVICES = listed(
    Service("health", "health", "GovernanceAgent", Control, Health, EVERY, "none, reads state only"),
    Service("capability.open", "governance", "GovernanceAgent", Open, Health, LABS, GATE, NATIVE, 120),
    Service("environment.load", "governance", "SEngine environments", EnvironmentPart, EnvironmentState, LABS,
            "healthy Governance gate and the digest of the whole environment", NATIVE),
    Service("spatial.distance", "spatial.distance", "SpatialAgent", Distance, Measurement, EVERY, GATE),
    Service("simulation.rollout", "simulation.rollout", "SimulationAgent", Rollout, Prediction, EVERY, GATE, NATIVE),
    *(Service(f"sgeo.{name}", f"sgeo.{name}", "SGEO services", Document, DocumentResult,
              frozenset((EDIT,)) if name in ("edit", "copy") else EVERY,
              "approval of the local user" if name in ("edit", "copy") else "healthy Governance gate")
      for name in ("inspect", "compile", "evaluate", "edit", "copy")),
    Service("simulation.study", "simulation.study", "SimulationAgent", Study, StudyResult, LABS, GATE, NATIVE, 120),
    Service("simulation.sample", "simulation.study", "SimulationAgent", Sampling, StudyResult, LABS, GATE, NATIVE, 120),
    Service("simulation.analyse", "simulation.study", "SimulationAgent", Analysis, AnalysisResult, LABS, GATE, NATIVE),
    Service("learning.start", "learning.evaluate", "LearningAgent", LearningStart, Authorised, LABS,
            GATE + ". Training also needs a session that the operator started for it", LEARN),
    Service("learning.step", "learning.evaluate", "LearningAgent", LearningStep, Decisions, LABS, GRANT, LEARN),
    Service("learning.checkpoint", "learning.train", "LearningAgent", LearningSave, Saved, frozenset((TRAIN,)), GRANT,
            LEARN),
    Service("learning.restore", "learning.evaluate", "LearningAgent", LearningRestore, Saved, LABS, GRANT, LEARN),
    *(Service(f"learning.{name}", "learning.evaluate", "LearningAgent", LearningStatus, LearnerState, LABS, GRANT, LEARN)
      for name in ("status", "stop", "abort")),
    Service("learning.versions", "learning.evaluate", "SLAI checkpoints", LearningStore, Stored, LABS, GATE, LEARN),
    Service("learning.export", "learning.evaluate", "SLAI checkpoints", LearningExport, Package, LABS, GATE, LEARN),
    Service("learning.prune", "learning.train", "SLAI checkpoints", LearningStore, Stored, frozenset((TRAIN,)), GATE,
            LEARN),
    Service("learning.import", "learning.train", "SLAI checkpoints", LearningImport, Stored, frozenset((TRAIN,)),
            GATE, LEARN),
)


def permitted(body, session):
    """The service that may answer this request in this kind of session, or None."""
    service = SERVICES.get(body.op)
    return service if service and type(body) is service.request and session in service.sessions else None
