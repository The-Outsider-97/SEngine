"""A physics run on its own thread, so a heavy scene never holds the interface.

The thread owns the native world from its creation to its end. Everybody else reads recorded
ticks, which never change once they are published. However the thread ends, every request gets
an answer and the native world is closed.
"""

import logging
import threading

from ..utils.engine_errors import EngineError
from .articulated import run_of

log = logging.getLogger("sengine.simulation")

CHUNK = 4  # ticks between two looks at the commands
PATIENCE = 10.0  # seconds that a request may take, unless its caller says otherwise
STARTING, READY, ENDED = "starting", "ready", "ended"


class LiveRun:
    """The interface of `Run` for any thread. `ready` is called on the owner thread, with an error or None.

    A request fails with "cancel" after `close`, with "run_unavailable" when no world can answer, and
    with "run_timeout" after its deadline. A native step cannot be interrupted safely, so a request
    that runs into its deadline is dropped, or its result is, and the step ends on its own thread.
    """

    def __init__(self, asset, settings, ready=lambda live, error: None):
        self.asset, self.settings, self.ready = asset, settings, ready
        self.error = None
        self._run, self._goal = None, 0
        self._orders, self._answering = [], None  # requests in line, and the one that runs now
        self._closed, self._state = False, STARTING
        self._wake = threading.Condition()
        self.thread = threading.Thread(target=self._own, name="sengine-physics", daemon=True)
        self.thread.start()

    # ---- Owner thread ----

    def _own(self):
        run = None
        try:
            try:
                run = run_of(self.asset, self.settings)
            except BaseException as exc:
                self.error = exc
                self.ready(self, exc)
                return
            with self._wake:
                self._run, self._state = run, READY
            self.ready(self, None)
            self._serve(run)
        except BaseException as exc:
            # Only the callback, or this loop itself, can fail here. Nobody waits for this thread's traceback.
            self.error = self.error or exc
            log.error("the physics thread ended: %s", type(exc).__name__, exc_info=True)
        finally:
            self._end(run)

    def _end(self, run):
        """Answer everybody who still waits, then close the world. Its close may take a while."""
        with self._wake:
            self._state, self._answering = ENDED, None
            left, self._orders = self._orders, []
        for _, answer in left:
            answer.fail(self._refusal())
        if run is not None:
            try:
                run.close()
            except BaseException as exc:
                self.error = self.error or exc
                log.error("the physics world did not close: %s", type(exc).__name__, exc_info=True)

    def _refusal(self):
        return EngineError("cancel") if self._closed else EngineError("conflict", "runtime", reason="run_unavailable")

    def _serve(self, run):
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._closed or self._orders or not self.error
                                    and min(self._goal, run.total) > run.tick)
                if self._closed:
                    return
                order = self._orders.pop(0) if self._orders else None
                self._answering = order and order[1]
                goal = self._goal
            try:
                if order is None:
                    run.advance(min(CHUNK, goal - run.tick))
                else:
                    order[1].give(order[0](run))
            except BaseException as exc:
                self.error = exc
                if order is not None:
                    order[1].fail(exc)

    def _ask(self, work, timeout=PATIENCE):
        """Run `work(run)` on the owner thread and wait for its result, at most `timeout` seconds."""
        if threading.current_thread() is self.thread:
            raise EngineError("conflict", "runtime", reason="run_unavailable")  # it would wait for itself
        order = work, _Answer()
        with self._wake:
            if self._closed or self._state != READY:
                raise self._refusal()
            self._orders.append(order)
            self._wake.notify_all()
        if not order[1].done.wait(timeout):
            with self._wake:
                if order in self._orders:  # never started, so it never will
                    self._orders.remove(order)
            if not order[1].done.is_set():
                raise EngineError("timeout", "runtime", reason="run_timeout")
        return order[1].result()

    # ---- Commands from any thread ----

    def want(self, tick):
        """Simulate up to this tick as soon as possible. Never waits."""
        with self._wake:
            self._goal = tick
            self._wake.notify_all()

    def hold(self, timeout=PATIENCE):
        """Stop at the newest finished tick."""
        with self._wake:
            self._goal = 0  # also when the answer comes too late
        return self._ask(lambda run: run.tick, timeout)

    def advance(self, count=1, timeout=PATIENCE):
        """Simulate up to `count` ticks and wait for them."""
        return self._ask(lambda run: run.advance(count), timeout)

    def reset(self, timeout=PATIENCE):
        def back(run):
            with self._wake:
                self._goal = 0
            self.error = None
            run.reset()

        self._ask(back, timeout)

    def close(self):
        """End the thread and its world. Does not wait for the present chunk. Safe to repeat.

        Everybody who waits is answered at once, also while a native step is still running.
        """
        with self._wake:
            self._closed = True
            left, self._orders = [answer for _, answer in self._orders], []
            if self._answering is not None:
                left.append(self._answering)
            self._wake.notify_all()
        for answer in left:
            answer.fail(EngineError("cancel"))

    def join(self, timeout=None):
        self.thread.join(timeout)
        return not self.thread.is_alive()

    # ---- Recorded ticks ----

    def __getattr__(self, name):
        if name not in READ or self.__dict__.get("_run") is None:
            raise AttributeError(name)
        return getattr(self._run, name)


# What other threads may use. None of it touches the native world.
READ = frozenset({"order", "parts", "moves", "total", "tick", "finished", "frames", "stats", "events", "missed", "peak", "busy", "joint",
                  "joints", "touching", "pushed", "hardest", "recorded", "pushes", "carrier", "rest",
                  "time", "matrices", "colliders", "digest", "conditions", "work", "help_work"})


class _Answer:
    """The first answer counts. A later one, of a step that ended after its caller was sent away, is dropped."""

    def __init__(self):
        self.done, self.value, self.error = threading.Event(), None, None
        self._once = threading.Lock()

    def _settle(self, value, error):
        with self._once:
            if not self.done.is_set():
                self.value, self.error = value, error
                self.done.set()

    def give(self, value):
        self._settle(value, None)

    def fail(self, error):
        self._settle(None, error)

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value
