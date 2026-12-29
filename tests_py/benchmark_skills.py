"""One tour, four controllers: the flat policy, the flat reference, the reference in a chain, and a chosen chain.

The tour is to drive to a station, stand still, raise the arm and bring the hand to a target. One policy learns all
of it. For the chosen chain, every skill gets the controller that finished it more often on the fixed episodes, the
reference where they are equal. Only then all four play the same held-out episodes, once.

usage: python benchmark_skills.py OUT.json [EPISODES] [UPDATES], with the variables of the training tests.
"""

import json
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from slai_engine.domain.contracts.training import FIXED_SEEDS, HELD_OUT_SEEDS, Budget, Learner, TrainingSpec
from slai_engine.experiments.protocol import wilson
from slai_engine.experiments.skills import Chain, Skill, unchanged
from slai_engine.simulation.conditions import work

from benchmark_pilot import LEARNER
from test_authored import SceneCase
from test_skills import chain, moving_arm, tour
from test_training import Bench

FIXED, FIRST = 24, 2_000  # held-out episodes that nothing else in this program uses


def played(project, compiled, seeds, skills, job):
    """Play the episodes and measure what they took."""
    parameters, out = compiled.parameters(), []
    for seed in seeds:
        began = time.perf_counter()
        found = Chain(parameters, seed, skills, job, current=lambda: unchanged(project, compiled)).run()
        spent = time.perf_counter() - began
        joules = work(parameters, seed, found.actions).motors if found.score else None
        out.append((seed, found, spent, joules))
    return out


def summary(rows):
    wins = sum(f.success for _, f, _, _ in rows)
    good = [(f, j) for _, f, _, j in rows if f.success]
    return dict(episodes=len(rows), success=wins / len(rows), interval=wilson(wins, len(rows)),
                endings=dict(Counter(f.reason for _, f, _, _ in rows)),
                stopped_in=dict(Counter(f.parts[-1].skill for _, f, _, _ in rows if not f.success)),
                decisions_of_wins=statistics.fmean(len(f.actions) for f, _ in good) if good else None,
                joules_of_wins=statistics.fmean(j for _, j in good) if good else None,
                seconds_per_episode=statistics.fmean(s for *_, s, _ in rows),
                seeds=[s for s, *_ in rows], wins=[bool(f.success) for _, f, _, _ in rows])


def finished(rows, skill):
    """How often a skill was played to its end."""
    return sum(p.ended in ("done", "won") for _, f, _, _ in rows for p in f.parts if p.skill == skill)


def main(out, episodes=48, updates=60):
    class Case(SceneCase):
        def runTest(self):
            pass

    Case.setUpClass()
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    bench = None
    try:
        handle, parts = moving_arm(Case.d)
        asset = Case.d.compile(handle)[0]
        bench = Bench(tmp.name)
        lab, project = bench.lab, Case.d.project
        compiled = lab.environments.freeze(asset, tour(asset.info.document, parts))
        budget = Budget(updates=updates, lanes=16, evaluate_every=max(1, updates // 5), evaluation_episodes=24)
        began = time.perf_counter()
        training = lab.train(TrainingSpec(parameters=compiled.parameters(), learner=Learner(**LEARNER), budget=budget), "Tour")
        training.join()
        if training.progress.state != "finished":
            raise RuntimeError(training.progress.message)
        trained = time.perf_counter() - began
        best = lab.registry.policy(training.model).best
        job = lab.policy(best.model, best.checkpoint.version)
        try:
            tries = {d: played(project, compiled, FIXED_SEEDS[:FIXED], chain(d), job) for d in ("policy", "reference")}
            names = [s.name for s in chain()]
            score = {n: {d: finished(tries[d], n) for d in tries} for n in names}
            learned, ruled = chain("policy"), chain("reference")
            mixed = tuple(p if p.driver == "policy" and score[p.name]["policy"] > score[p.name]["reference"] else r
                          for p, r in zip(learned, ruled))
            seeds = HELD_OUT_SEEDS[FIRST:FIRST + episodes]
            most = compiled.parameters().horizon
            ways = {"flat policy": (Skill("all", "policy", most),), "flat reference": (Skill("all", "reference", most),),
                    "chain of the policy": learned, "chosen chain": mixed}
            found = {n: summary(played(project, compiled, seeds, w, job)) for n, w in ways.items()}
            job.stop()
        except BaseException:
            job.release()
            raise
        result = dict(learner=LEARNER, progress=[(n, e.success, e.reward) for n, e in training.progress.evaluations
                                                 if e.controller == "policy"], training_seconds=round(trained, 1), budget=budget.model_dump(), version=best.checkpoint.version,
                      policy=best.checkpoint.policy.parameter_hash, skills_finished_on_fixed=score, fixed_episodes=FIXED,
                      chosen={s.name: s.driver for s in mixed}, held_out=found)
        Path(out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({k: v for k, v in result.items() if k != "held_out"}), flush=True)
        for n, s in found.items():
            print(n, {k: v for k, v in s.items() if k not in ("seeds", "wins")}, flush=True)
    finally:
        if bench:
            bench.close()
        tmp.cleanup()
        Case.doClassCleanups()


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
