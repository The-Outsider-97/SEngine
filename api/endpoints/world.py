"""Drop scenario. Only the owner commits validated commands."""

from concurrent.futures import ThreadPoolExecutor
from ..._native import Conflict
from ...domain.contracts.world import Proposal
from ...simulation.scenario import drop, execute
from ..contracts.requests import Rollout
from ...utils.engine_errors import EngineError
from ...integrations.slai.client import State


def allowed(mask):
    if (
        type(mask) is not tuple
        or len(mask) != 3
        or any(type(v) is not bool for v in mask)
        or not any(mask)
    ):
        raise ValueError("expected three action flags with a legal move")
    return tuple(i for i, v in enumerate(mask) if v)


class DropSession:
    def __init__(self, worker):
        self.worker = worker
        self.world = drop()
        self.world.start()
        self.executed = ()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending = None

    def request(self, target, mask):
        stamp = self.world.snapshot().stamp
        if (
            self._pending
            or not stamp.run
            or stamp.tick != len(self.executed)
            or stamp.tick >= 64
        ):
            raise Conflict("busy or incompatible history")
        if type(target) not in (float, int) or not -2 <= target <= 2:
            raise ValueError("target outside fixture")
        actions = allowed(mask)
        worker = self.worker
        if worker.state != State.READY:
            raise EngineError("permission")
        identity = (worker.session, worker.scope)
        history = self.executed

        def predict():
            candidates = []
            for action in actions:
                result = worker.call(
                    Rollout(
                        op="simulation.rollout",
                        world=stamp.world,
                        run=stamp.run,
                        revision=stamp.revision,
                        actions=history + (action,),
                    )
                )
                if result.tick != stamp.tick + 1:
                    raise Conflict("prediction tick")
                candidates.append(Proposal(action, result.x, stamp.tick))
            return min(candidates, key=lambda p: abs(p.predicted_x - target))

        self._pending = (stamp, identity, self._pool.submit(predict))

    def proposal(self):
        if not self._pending:
            raise Conflict("no pending request")
        return self._pending[2].result()

    def commit(self, proposal, mask):
        if not self._pending:
            raise Conflict("no pending request")
        stamp, identity, future = self._pending
        self._pending = None
        worker = self.worker
        if (
            proposal is not future.result()
            or proposal.action not in allowed(mask)
            or worker.state != State.READY
            or worker.process is None
            or worker.process.poll() is not None
            or worker.cancelled.is_set()
            or identity != (worker.session, worker.scope)
        ):
            raise EngineError("permission")
        if (
            worker.project.validate().revision != worker.scope.revision
            or worker.project.run != worker.scope.run
        ):
            raise Conflict("project changed")
        result = execute(self.world, stamp, proposal.action)
        self.executed += (proposal.action,)
        return result

    def close(self):
        self._pending = None
        self._pool.shutdown(wait=True, cancel_futures=True)
        self.world.stop()
