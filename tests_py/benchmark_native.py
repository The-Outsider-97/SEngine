"""Run each scene in its own Linux process against the installed release wheel."""

import json
import resource
import statistics
import sys
import time

from slai_engine._native import Edit, Entity
from slai_engine.simulation.scenario import drop


def benchmark(count):
    if count not in (1, 16):
        raise ValueError("use 1 or 16")
    world = drop()
    edits = []
    for i in range(1, count):
        ball = Entity()
        ball.instance = str(i)
        ball.shape = "sphere"
        ball.mass = 1
        ball.position = (0.35 * (i % 4), 0.35 * (i // 4), 2.0)
        edits.append(Edit(None, ball))
    if edits:
        world.apply(world.snapshot().stamp, edits)
    world.start()
    snapshot = world.step(world.snapshot().stamp, 300)
    samples = []
    for _ in range(3000):
        before = time.perf_counter_ns()
        snapshot = world.step(snapshot.stamp)
        samples.append(time.perf_counter_ns() - before)
    print(
        json.dumps(
            dict(
                balls=count,
                median_us=statistics.median(samples) / 1000,
                p95_us=sorted(samples)[2849] / 1000,
                ticks_per_s=3e12 / sum(samples),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )


if __name__ == "__main__":
    benchmark(int(sys.argv[1]))
