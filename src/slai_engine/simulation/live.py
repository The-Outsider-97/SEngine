"""A physics run on its own thread, so a heavy scene never holds the interface.

The thread owns the native world from its creation to its end. Everybody else reads recorded
ticks, which never change once they are published.
"""

import threading

from ..utils.engine_errors import EngineError
from .articulated import run_of

CHUNK = 4  # ticks between two looks at the commands


class LiveRun:
    """The interface of `Run` for any thread. `ready` is called on the owner thread, with an error or None."""

    def __init__(self, asset, settings, ready=lambda live, error: None):
        self.asset, self.settings, self.ready = asset, settings, ready
        self.error = None
        self._run, self._goal = None, 0
        self._orders, self._closed = [], False
        self._wake = threading.Condition()
        self.thread = threading.Thread(target=self._own, name="sengine-physics", daemon=True)
        self.thread.start()

    # ---- Owner thread ----

    def _own(self):
        try:
            run = run_of(self.asset, self.settings)
        except BaseException as exc:
            self.error = exc
            self.ready(self, exc)
            return
        self._run = run
        self.ready(self, None)
        try:
            self._serve(run)
        finally:
            run.close()

    def _serve(self, run):
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._closed or self._orders or not self.error
                                    and min(self._goal, run.total) > run.tick)
                if self._closed:
                    for _, answer in self._orders:
                        answer.fail(EngineError("cancel"))
                    self._orders.clear()
                    return
                order = self._orders.pop(0) if self._orders else None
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

    def _ask(self, work):
        """Run `work(run)` on the owner thread and wait for its result."""
        answer = _Answer()
        with self._wake:
            if self._closed or self._run is None:
                raise EngineError("cancel")
            self._orders.append((work, answer))
            self._wake.notify()
        return answer.wait()

    # ---- Commands from any thread ----

    def want(self, tick):
        """Simulate up to this tick as soon as possible. Never waits."""
        with self._wake:
            self._goal = tick
            self._wake.notify()

    def hold(self):
        """Stop at the newest finished tick."""
        return self._ask(self._hold)

    def _hold(self, run):
        with self._wake:
            self._goal = run.tick
        return run.tick

    def advance(self, count=1):
        """Simulate up to `count` ticks and wait for them."""
        return self._ask(lambda run: run.advance(count))

    def reset(self):
        def back(run):
            with self._wake:
                self._goal = 0
            self.error = None
            run.reset()

        self._ask(back)

    def close(self):
        """End the thread and its world. Does not wait for the present chunk."""
        with self._wake:
            self._closed = True
            self._wake.notify()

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
                  "time", "matrices", "colliders", "digest"})


class _Answer:
    def __init__(self):
        self.done, self.value, self.error = threading.Event(), None, None

    def give(self, value):
        self.value = value
        self.done.set()

    def fail(self, error):
        self.error = error
        self.done.set()

    def wait(self):
        self.done.wait()
        if self.error is not None:
            raise self.error
        return self.value
