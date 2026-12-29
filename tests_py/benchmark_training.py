"""Measures the lab on this computer and prints JSON. Needs the same variables as the training tests."""

import json
import statistics
import tempfile
import time
import unittest
from uuid import uuid4

import psutil

from slai_engine.api.contracts.requests import Study, Case
from slai_engine.domain.contracts.environment import DropParameters, ReachParameters
from slai_engine.simulation.tasks import make
from slai_engine.training.dataset import chooser, drive
from slai_engine.training.environment_adapter import Lanes, LearningJob
from test_training import LEARNS, Bench, small


def native(parameters, seconds=2.0):
    """Decisions per second of the physics and scoring alone."""
    task, count, began, seed = make(parameters), 0, time.perf_counter(), 0
    while time.perf_counter() - began < seconds:
        task.reset(seed)
        count += len(drive(task, chooser("random", seed))[1])
        seed += 1
    return round(count / (time.perf_counter() - began))


def used(pids):
    """Processor seconds and memory in MB of the host and the worker."""
    out = [psutil.Process(p) for p in pids]
    return sum(sum(p.cpu_times()[:2]) for p in out), [round(p.memory_info().rss / 2**20) for p in out]


def learned(worker, parameters, lanes, episodes, mode):
    spec = small(-(-episodes // lanes), lanes, 0, 2, parameters=parameters)  # the worker enforces this budget
    job = LearningJob(worker, spec, uuid4(), "train")
    try:
        worlds, turns = Lanes(parameters, lanes), []
        step = job.step

        def timed(rows):
            began = time.perf_counter()
            out = step(rows)
            turns.append(time.perf_counter() - began)
            return out

        job.step = timed
        pids = psutil.Process().pid, worker.process.pid
        busy, began = used(pids)[0], time.perf_counter()
        batch = worlds.run(job, range(episodes), mode)
        spent = time.perf_counter() - began
        after, memory = used(pids)
        began = time.perf_counter()
        job.save()
        saved = time.perf_counter() - began
    finally:
        job.stop()
    count = sum(s.decisions for s in batch.scores)
    return {"lanes": lanes, "mode": mode, "decisions": count, "decisions_per_second": round(count / spent),
            "turn_ms_median": round(statistics.median(turns) * 1000, 2),
            "turn_ms_p95": round(sorted(turns)[int(len(turns) * 0.95)] * 1000, 2),
            "worker_share": round(sum(turns) / spent, 3), "updates": len(batch.updates),
            "processor_cores": round((after - busy) / spent, 2), "host_mb": memory[0], "worker_mb": memory[1],
            "checkpoint_ms": round(saved * 1000, 1)}


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Benchmark(unittest.TestCase):
    def test_measure(self):
        out = {"native_decisions_per_second": {p.task: native(p) for p in (ReachParameters(), DropParameters())}}
        with tempfile.TemporaryDirectory() as tmp:
            bench = Bench(tmp)
            try:
                began = time.perf_counter()
                worker = bench.lab.worker("learning.train")
                out["worker_start_seconds"] = round(time.perf_counter() - began, 2)
                arm = ReachParameters()
                out["training"] = [learned(worker, arm, lanes, max(lanes, 4), mode) for lanes, mode in
                                   ((1, "train"), (4, "train"), (16, "train"), (48, "train"), (16, "evaluate"))]
                cases = tuple(Case(name=str(i), parameters=arm, seed=i, actions=(-1,)) for i in range(24))
                body = Study(op="simulation.study", schema_hash=make(arm).environment.schema, cases=cases)
                began = time.perf_counter()
                worker = bench.lab.worker("simulation.study")  # proves the agent on first use
                out["agent_open_seconds"] = round(time.perf_counter() - began, 2)
                began = time.perf_counter()
                reply = worker.call(body)
                spent = time.perf_counter() - began
                out["simulation_agent_decisions_per_second"] = round(
                    sum(r.score.decisions for r in reply.results) / spent)
                process = psutil.Process(worker.process.pid)
                out["worker_memory_mb"] = round(process.memory_info().rss / 2**20)
                out["host_memory_mb"] = round(psutil.Process().memory_info().rss / 2**20)
                began = time.perf_counter()
                bench.close()
                out["worker_stop_seconds"] = round(time.perf_counter() - began, 2)
            finally:
                bench.close()
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    unittest.main()
