"""The learning pilot: several learner seeds on one task, judged on episodes and layouts that nobody trained on.

A cart is pushed to a target past a pillar. Every learner seed gets the same number of updates. Afterwards the
chosen version, the rule-based reference and random actions play the same held-out episodes, once with starts as in
training, and once with starts outside the training area. Nothing is selected on those results.

usage: python benchmark_pilot.py OUT.json [SEEDS] [UPDATES], with the variables of the training tests.
"""

import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from random import Random
from uuid import uuid4

from slai_engine.assets import library
from slai_engine.domain.contracts.asset import Add, Body, Collider, Component
from slai_engine.domain.contracts.authored import Contacts, Definition, ReachGoal, Start, Thruster
from slai_engine.domain.contracts.experiment import ExperimentSpec, PolicyVersion
from slai_engine.domain.contracts.training import Budget, Learner, TrainingSpec
from slai_engine.simulation.conditions import conditions, work
from slai_engine.simulation.tasks import make
from slai_engine.training.dataset import baseline, unpacked
from slai_engine.training.model_registry import across, measured, trained

import test_documents
from test_authored import at
from test_training import Bench

EPISODES = 96  # of every group. Of the wide starts about three quarters lie outside the training area
WIDE = 2.0
# The usual settings learned nothing here: the policy stood still. These, and the longer decisions of the task, were
# found with learner seed 1 on the fixed episodes. So the pilot starts at another seed, and never looked back.
LEARNER, FIRST_SEED = dict(learning_rate=1.0, gamma=0.95, entropy=0.01), 11


def yard(documents):
    """A cart on a floor, and a pillar between it and its target."""
    ids = {n: uuid4() for n in ("Floor", "Pillar", "Cart")}
    box = Component(body=Body(dynamic=False, friction=0.1), collider=Collider(type="box"))
    handle = documents.copy(library.read("templates/empty.sgeo"), "Yard", approved=True)
    return documents.edit(handle, [
        Add(op="add", id=ids["Floor"], name="Floor", shape="box", size=(12.0, 12.0, 0.2), transform=at(z=-0.1), component=box),
        Add(op="add", id=ids["Pillar"], name="Pillar", shape="box", size=(0.5, 0.5, 1.0), transform=at(z=0.5), component=box),
        Add(op="add", id=ids["Cart"], name="Cart", shape="box", size=(0.4, 0.4, 0.2), transform=at(x=-1.6, z=0.1),
            component=Component(body=Body(mass=4.0, friction=0.1), collider=Collider(type="box"))),
    ], approved=True), ids


def definition(document, ids):
    return Definition(
        id=uuid4(), name="Past the pillar", document=document, thrusters=(Thruster(body=ids["Cart"], force=12.0),),
        goal=ReachGoal(object=ids["Cart"], center=(1.6, 0.6, 0.1), half=(0.0, 0.0, 0.0)),
        rules=(Contacts(objects=(ids["Cart"],)),), start=Start(offset=(0.4, 0.6, 0.0)), tolerance=0.2, dwell=2,
        horizon=50, decision_ticks=12)


def outside(parameters, seeds, offset):
    """The seeds whose start lies where no training episode with the usual spread can start."""
    task, out = make(parameters), []
    part = task.plan.free[0]
    home = task.plan.scene.parts[part].position
    for seed in seeds:
        task.reset(seed)
        place = task.entities[part].position
        out.append(any(abs(p - h) > o for p, h, o in zip(place, home, offset) if o))
    return out


def summary(group, parameters, keep):
    """Success, collisions, effort and time of the kept episodes of one group."""
    rows = [(s, unpacked(t)) for s, t, k in zip(group.scores, group.tracks, keep) if k]
    joules = [work(parameters, s.seed, a).motors for s, a in rows]
    return dict(episodes=len(rows), success=sum(s.success for s, _ in rows) / len(rows),
                collisions=sum(s.outcome == "collision" for s, _ in rows) / len(rows),
                reward=statistics.fmean(s.reward for s, _ in rows), decisions=statistics.fmean(s.decisions for s, _ in rows),
                joules=statistics.fmean(joules), distance=statistics.fmean(s.distance for s, _ in rows),
                exact_replay=group.verified / len(group.scores))


def interval(values, rng=None, draws=10_000):
    """Mean and 95 % bootstrap interval over learner seeds, which are the independent samples here."""
    rng = rng or Random(1)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return dict(mean=statistics.fmean(values), low=means[int(draws * 0.025)], high=means[int(draws * 0.975)],
                spread=statistics.stdev(values) if len(values) > 1 else 0.0, values=list(values))


def pilot(bench, compiled, seeds, updates):
    lab, normal = bench.lab, compiled.parameters()
    wide = normal.model_copy(update={"spread": WIDE})
    budget = Budget(updates=updates, lanes=16, evaluate_every=updates // 5, evaluation_episodes=48, minutes=30)
    runs, policies = [], []
    for seed in seeds:
        began = time.perf_counter()
        job = lab.train(TrainingSpec(parameters=normal, learner=Learner(seed=seed, **LEARNER), budget=budget), f"Pilot {seed}")
        job.join()
        if job.progress.state != "finished":
            raise RuntimeError(job.progress.message)
        best = lab.registry.policy(job.model).best
        policies.append(lab.registry.policy(job.model))
        own = measured(best, "policy", "held-out")
        run = dict(learner_seed=seed, seconds=round(time.perf_counter() - began, 1), updates=len(job.progress.points),
                   decisions=job.progress.decisions, refused=job.progress.rejected, version=best.checkpoint.version,
                   policy=best.checkpoint.policy.parameter_hash, trained=[r.model_dump() for r in trained(best)],
                   first_fixed=measured(policies[-1].versions[0], "policy", "fixed").success,
                   final_fixed=measured(best, "policy", "fixed").success, final_held_out=own.success, layouts={})
        wanted = PolicyVersion(model=best.model, version=best.checkpoint.version, parameter_hash=run["policy"])
        for name, parameters in (("usual starts", normal), ("unseen starts", wide)):
            spec = ExperimentSpec(kind="compare", parameters=parameters, controllers=("policy", "reference", "random"),
                                  policy=wanted, episodes=EPISODES, seed=7)
            study = lab.experiment(spec, f"{name}, learner seed {seed}")
            study.join()
            if study.status.state != "finished" or not study.status.result.verified:
                raise RuntimeError(study.status.message)
            found = study.status.result
            episodes = [s.seed for s in found.groups[0].scores]
            assert all([s.seed for s in g.scores] == episodes for g in found.groups)
            assert not any(r.first <= s < r.stop for r in trained(best) for s in episodes)
            keep = [True] * EPISODES if parameters is normal else outside(parameters, episodes, (0.4, 0.6, 0.0))
            run["layouts"][name] = {g.controller: summary(g, parameters, keep) for g in found.groups}
            run["episodes"] = [min(episodes), max(episodes)]
        runs.append(run)
        print(json.dumps(run), flush=True)
    totals = {}
    for name in runs[0]["layouts"]:
        rows = [r["layouts"][name] for r in runs]
        totals[name] = {c: {k: interval([r[c][k] for r in rows]) for k in ("success", "collisions", "reward", "joules")}
                        for c in ("policy", "reference", "random")}
        totals[name]["policy minus reference"] = interval([r["policy"]["success"] - r["reference"]["success"] for r in rows])
        totals[name]["policy minus random"] = interval([r["policy"]["success"] - r["random"]["success"] for r in rows])
    ranked = across(policies) if len(policies) > 1 else None
    return dict(runs=runs, totals=totals, budget=budget.model_dump(), learner=LEARNER, conditions=conditions(normal).model_dump(mode="json"),
                ranked=ranked and dict(versions=list(ranked.versions), success=list(ranked.success)))


def main(out, seeds=5, updates=60):
    class Host(test_documents.DocumentsTest):
        def runTest(self):
            pass

    host = Host()
    host.setUp()
    try:
        handle, ids = yard(host.d)
        asset = host.d.compile(handle)[0]
        d = definition(asset.info.document, ids)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            bench = Bench(tmp)
            try:
                compiled = bench.lab.environments.freeze(asset, d)
                for c in ("reference", "random"):  # a task that is trivial or impossible would show nothing
                    found = baseline(compiled.parameters(), c, "fixed", range(1_000_000_000, 1_000_000_032))
                    print(c, found.success, {s.outcome for s in found.scores}, flush=True)
                if not seeds:
                    return
                result = pilot(bench, compiled, range(FIRST_SEED, FIRST_SEED + seeds), updates)
            finally:
                bench.close()
    finally:
        host.doCleanups()
    result.update(machine=platform.platform(), processors=os.cpu_count(), python=platform.python_version())
    Path(out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
