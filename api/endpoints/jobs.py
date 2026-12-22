"""The lab of an open project: training, experiments and played policies.

The editor, the command line and Python callers use this one object, so all of them see the
same jobs. It owns a separate SLAI worker process that starts with the first job.
"""

import threading

from ...domain.contracts.training import Budget, TrainingSpec
from ...experiments.evidence import Evidence
from ...experiments.runner import Runner
from ...games.game_project import GameProject
from ...integrations.slai.client import State
from ...training.environment_adapter import LearningJob
from ...training.model_registry import Registry
from ...training.trainer import Trainer
from ...utils.engine_errors import EngineError


class Lab:
    def __init__(self, project, make_worker, training=False):
        """`make_worker(training)` returns a stopped lab worker. Training stays off until it is allowed."""
        self.project, self.root = project, project.root
        self.make_worker, self.training = make_worker, training is True
        self.registry = Registry(self.root)
        self.evidence = Evidence(self.root)
        self.game = GameProject(self.root, project.manifest.project)
        self.trainer = self.runner = self._worker = None
        self.closed = False
        self._lock = threading.Lock()
        self._closing = threading.Lock()

    # ---- Worker ----

    def worker(self, capability):
        """The running lab worker, if it proved `capability`. A failed one is replaced here only."""
        with self._lock:
            if self.closed:
                raise EngineError("cancel")
            worker = self._worker
            if (worker is None or worker.state not in (State.READY, State.DEGRADED) or worker.process.poll() is not None
                    or worker.training != self.training):
                if worker is not None:
                    worker.stop()
                worker = self._worker = self.make_worker(self.training)
                worker.start()
        if worker.report.capabilities[capability].status != "ready":
            raise EngineError("capability")
        return worker

    @property
    def process(self):
        """The present worker for status displays, or None before the first job."""
        return self._worker

    def capabilities(self):
        """What the running worker proved, or None before the first job."""
        worker = self._worker
        return dict(worker.report.capabilities) if worker is not None and worker.report is not None else None

    def why(self, capability):
        """The exact reason why a capability is missing."""
        found = (self.capabilities() or {}).get(capability)
        return found.reason if found is not None and found.status != "ready" else None

    def allow_training(self, on):
        """The operator's switch. The worker process is replaced, because its rights are fixed."""
        if self.busy():
            raise EngineError("conflict")
        self.training = on is True

    # ---- Jobs ----

    def busy(self):
        return any(j is not None and j.active for j in (self.trainer, self.runner))

    def train(self, spec, name, *, model=None, version=None, changed=lambda: None):
        """Start one training job. `model` and `version` continue a saved policy."""
        if not self.training:
            raise EngineError("permission", reason="training_disabled")
        if self.busy():
            raise EngineError("conflict")
        if (model is None) != (version is None):
            raise EngineError("validation")
        if model is not None:
            saved = self.registry.records(model).load(version)
            if saved.spec.parameters.task != spec.parameters.task:
                raise EngineError("validation")
        self.trainer = Trainer(self, spec, name, model=model, version=version, changed=changed)
        return self.trainer.start()

    def experiment(self, spec, name, *, changed=lambda: None):
        if self.busy():
            raise EngineError("conflict")
        self.runner = Runner(self, spec, name, changed=changed)
        return self.runner.start()

    def policy(self, model, version):
        """A session in which a saved version answers. It cannot learn."""
        saved = self.registry.records(model).load(version)
        spec = TrainingSpec(parameters=saved.spec.parameters, learner=saved.spec.learner, budget=Budget())
        job = LearningJob(self.worker("learning.evaluate"), spec, model, "evaluate", version)
        if job.policy.parameter_hash != saved.checkpoint.policy.parameter_hash:
            job.stop()
            raise EngineError("asset")
        return job

    def close(self, timeout=20):
        """Stop jobs, then the worker. Unsaved learning is lost, saved versions stay.

        A second caller waits for the first, so the worker is gone whenever this returns.
        """
        with self._closing:
            self.closed = True
            busy = [job for job in (self.trainer, self.runner) if job is not None and job.active]
            for job in busy:
                job.stop()
            starting = self._worker
            if starting is not None and busy:
                starting.cancel()  # do not wait for a start or an answer that a job is waiting for
            with self._lock:
                worker, self._worker = self._worker, None
            if worker is not None and worker is not starting and busy:
                worker.cancel()
            done = all(job.join(timeout) for job in (self.trainer, self.runner) if job is not None)
            if worker is not None:
                worker.stop()
            return done

