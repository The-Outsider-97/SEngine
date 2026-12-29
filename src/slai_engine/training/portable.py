"""Moves policy versions in and out of a project, and deletes the ones nothing refers to."""

import time
from dataclasses import dataclass
from importlib.metadata import version as installed
from uuid import uuid4

from ..api.contracts.requests import LearningExport, LearningImport, LearningStore
from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.training import Budget, Evaluation, Origin, PolicyPackage, TrainingSpec
from ..projects.records import sealed, unsealed
from ..simulation.conditions import conditions
from ..simulation.tasks import environment_of
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import atomic_write, regular_input
from .dataset import build, judge, verify
from .environment_adapter import Lanes, LearningJob
from .model_registry import bound, leaked, measured

LIMIT = 4 * 1024**2


@dataclass(frozen=True)
class Imported:
    record: object
    episodes: int  # evaluated again in this project
    exact: int  # identical to what the package claims
    equivalent: int  # the same within the tolerance for another build
    ending: int = 0  # the same final state, for a claim without a fingerprint of the trajectory

    @property
    def confirmed(self):
        return self.exact + self.ending + self.equivalent == self.episodes


def export(lab, model, version, path):
    """Write one version to `path`. Existing files are not replaced."""
    record = lab.registry.load(model, version)
    if path.exists():
        raise EngineError("conflict", reason="protected")
    reply = lab.worker("learning.evaluate").call(LearningExport(
        op="learning.export", model=model, version=version, policy=record.checkpoint.policy.parameter_hash))
    if reply.checkpoint.policy != record.checkpoint.policy:
        raise EngineError("asset")
    settings = record.spec.parameters
    package = PolicyPackage(record=record, sha256=reply.sha256, archive=reply.archive, environment=lab.environments.get(
        settings.environment) if settings.task == "authored" else None)
    atomic_write(path, sealed(package))
    return package


def read(path):
    with regular_input(path, limit=LIMIT) as (stream, _):
        return unsealed(PolicyPackage, stream.read(LIMIT + 1))


def bring(lab, path, name=None, gate=lambda: None):
    """Add a packaged version as a new policy of this project, with evidence measured here."""
    package = read(path)
    old = package.record
    if package.environment is not None:
        if old.spec.parameters.task != "authored" or package.environment.key != old.spec.parameters.environment:
            raise EngineError("asset", reason="other_environment")
        lab.environments.keep(package.environment)
    environment = environment_of(old.spec.parameters)
    if (not bound(old) or leaked(old) or old.checkpoint.schema_hash != environment.schema
            or old.scenario != scenario_hash(environment, old.spec.parameters)):
        raise EngineError("asset", reason="other_environment")
    began, model, version = time.monotonic(), uuid4(), old.checkpoint.version
    policy = old.checkpoint.policy
    worker = lab.worker("learning.train", old.spec.parameters)
    found, = worker.call(LearningImport(
        op="learning.import", model=model, version=version, policy=policy.parameter_hash,
        schema_hash=environment.schema, sha256=package.sha256, archive=package.archive)).checkpoints
    try:
        spec = TrainingSpec(parameters=old.spec.parameters, learner=old.spec.learner, budget=Budget())
        job = LearningJob(worker, spec, model, "evaluate", version, policy=policy.parameter_hash)
        try:
            lanes, evaluations, verdicts = Lanes(spec.parameters, spec.budget.lanes), [], []
            for split in ("fixed", "held-out"):
                claimed = measured(old, "policy", split)
                if claimed is None:
                    continue
                batch = lanes.run(job, [s.seed for s in claimed.scores], "evaluate", gate)
                evaluations.append(Evaluation(
                    controller="policy", split=split, scenario=old.scenario, policy=job.policy,
                    scores=tuple(batch.scores),
                    verified=sum(verify(spec.parameters, a, s, gate) for a, s in zip(batch.actions, batch.scores))))
                verdicts += [judge(a, b, old.build == build()) for a, b in zip(claimed.scores, batch.scores)]
        finally:
            job.stop()
        record = lab.registry.save(old.model_copy(update=dict(
            model=model, job=job.id, name=name or old.name, project=worker.scope.project,
            project_revision=worker.scope.revision, slai=worker.hello.commit, sengine=installed("sengine"),
            build=build(), checkpoint=found, restored_from=None, conditions=conditions(spec.parameters), evaluations=tuple(evaluations),
            seconds=time.monotonic() - began,
            origin=Origin(project=old.project, model=old.model, version=version, scenario=old.scenario))))
    except BaseException:
        try:
            worker.call(LearningStore(op="learning.prune", model=model, versions=(version,)))
        except EngineError:
            pass  # the worker is gone. Unreferenced weights are harmless
        raise
    return Imported(record, len(verdicts), verdicts.count("exact"), verdicts.count("equivalent"),
                    verdicts.count("ending"))


def removable(lab, model, keep=8):
    """Versions that nothing refers to: not the best, not one of the `keep` newest, not used as evidence."""
    policy = lab.registry.policy(model)
    kept = {v.checkpoint.version for v in policy.versions[-max(1, keep):]}
    kept.add((policy.best or policy.latest).checkpoint.version)
    kept |= {v.restored_from for v in policy.versions if v.restored_from}
    experiments, _ = lab.evidence.all()
    used = [e.spec.policy for e in experiments] + [r.policy for r in lab.game.game.rounds]
    kept |= {p.version for p in used if p is not None and p.model == model}
    return [v.checkpoint.version for v in policy.versions if v.checkpoint.version not in kept]


def prune(lab, model, keep=8):
    """Delete them, weights first, so an interrupted run can simply be repeated."""
    names = removable(lab, model, keep)
    worker = lab.worker("learning.train") if names else None
    for part in (tuple(names[i:i + 32]) for i in range(0, len(names), 32)):
        left = worker.call(LearningStore(op="learning.prune", model=model, versions=part)).checkpoints
        if left:
            raise EngineError("storage")
        for name in part:
            lab.registry.records(model).remove(name)
    return names
