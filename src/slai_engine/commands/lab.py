"""Command line for training, experiments and policies. It drives the same Lab as the editor."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

from ..domain.contracts.authored import Definition
from ..domain.contracts.environment import DropParameters, ReachParameters, task_key
from ..domain.contracts.experiment import Axis, ExperimentSpec, PolicyVersion
from ..domain.contracts.training import FIXED_SEEDS, HELD_OUT_SEEDS, Budget, TrainingSpec
from ..experiments import evidence as records
from ..experiments.evidence import Evidence
from ..games.game_project import GameProject
from ..games.play_session import Play
from ..projects.environments import Environments, draft
from ..projects.persistence import head
from ..projects.project_manager import Project
from ..settings import load_settings
from ..training.dataset import baseline, judge, repeat
from ..training.model_registry import REPEATS, Registry, across, measured
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import canonical_bytes, read_bytes

COMMANDS = ("train", "experiment", "play", "policies", "reproduce", "export", "import", "prune", "environment", "evidence")
TASKS = {"arm-reach": ReachParameters, "drop-target": DropParameters}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise EngineError("validation")


def worker_flags(sub, required=True):
    for flag in ("slai-root", "worker-python", "key-file"):
        sub.add_argument("--" + flag, type=Path, required=required)
    sub.add_argument("--state-dir", type=Path)
    sub.add_argument("--user", type=Path)


def parser():
    out = Parser(prog="sengine", allow_abbrev=False)
    commands = out.add_subparsers(dest="command", required=True, parser_class=Parser)
    for name, about in (("train", "Train a policy in the native simulation"),
                        ("experiment", "Measure controllers over common episodes"),
                        ("play", "Run one round with a policy or the reference controller"),
                        ("policies", "List saved policy versions and their measured results"),
                        ("reproduce", "Repeat recorded experiments and rounds bit for bit"),
                        ("export", "Write one policy version to a portable package"),
                        ("import", "Add a policy package and measure it again"),
                        ("prune", "Delete versions of a policy that nothing refers to")):
        sub = commands.add_parser(name, help=about, description=about, allow_abbrev=False)
        sub.add_argument("--project", type=Path, required=True)
        if name in ("policies", "reproduce"):
            continue
        worker_flags(sub)
        if name in ("export", "import"):
            sub.add_argument("--file", type=Path, required=True)
        if name in ("import", "prune"):
            sub.add_argument("--enable-training", action="store_true", help="allow changes to policies for this command")
        if name == "prune":
            sub.add_argument("--keep", type=int, default=8, help="newest versions to keep in any case")
        if name in ("export", "prune"):
            sub.add_argument("--policy", metavar="MODEL[/VERSION]", required=True)
        if name == "import":
            sub.add_argument("--name")
        if name in ("export", "import", "prune"):
            continue
        sub.add_argument("--task", choices=TASKS)
        sub.add_argument("--environment", metavar="ID", type=UUID, help="environment of this project, in place of --task")
        sub.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change one task parameter")
        sub.add_argument("--seed", type=int, default=1)
        sub.add_argument("--policy", metavar="MODEL[/VERSION]", help="saved policy, by default its best version")
        if name == "train":
            sub.add_argument("--enable-training", action="store_true", help="allow training for this command")
            sub.add_argument("--name", default="Policy")
            sub.add_argument("--repeats", type=int, default=1, help="train again from the next seeds and report the spread")
            sub.add_argument("--updates", type=int)
            sub.add_argument("--lanes", type=int)
            sub.add_argument("--minutes", type=float)
            sub.add_argument("--evaluate-every", type=int)
            sub.add_argument("--evaluation-episodes", type=int)
        if name == "experiment":
            sub.add_argument("--name", default="Experiment")
            sub.add_argument("--kind", choices=("compare", "sweep", "sensitivity", "random"), default="compare")
            sub.add_argument("--axis", metavar="NAME=A,B,C")
            sub.add_argument("--episodes", type=int, default=20)
            sub.add_argument("--controllers", default="reference,random")
        if name == "play":
            sub.add_argument("--driver", choices=("policy", "reference"), default="policy")
    about = "Export an experiment for another project or a spreadsheet, or import one after repeating it"
    sub = commands.add_parser("evidence", help=about, description=about, allow_abbrev=False)
    sub.add_argument("action", choices=("list", "export", "import"))
    sub.add_argument("--project", type=Path, required=True)
    sub.add_argument("--id", type=UUID, help="experiment to export")
    sub.add_argument("--file", type=Path, help=".json for another project, .csv for a table of all episodes")
    about = "Turn a scene of the project into a task: list, draft, save, check or remove"
    sub = commands.add_parser("environment", help=about, description=about, allow_abbrev=False)
    sub.add_argument("action", choices=("list", "draft", "save", "check", "remove"))
    sub.add_argument("--project", type=Path, required=True)
    worker_flags(sub, required=False)  # `draft` and `check` compile the scene, the rest is offline
    sub.add_argument("--document", type=UUID, help="scene to draft an environment for")
    sub.add_argument("--name", default="Environment")
    sub.add_argument("--file", type=Path, help="definition to write (draft) or to read (save), as JSON")
    sub.add_argument("--id", type=UUID, help="environment to check or remove")
    sub.add_argument("--episodes", type=int, default=20)
    return out


def say(**values):
    print(canonical_bytes(values).decode(), flush=True)


def parameters(args, service, base=None):
    """Task parameters from defaults, an environment or a saved policy, with the changes of `--set`."""
    if args.environment is not None:
        if args.task:
            raise EngineError("validation")
        fresh = compiled(args, service.project, service.environments, args.environment).parameters()
        if base is None:
            base = fresh
        elif base.task != "authored":
            raise EngineError("validation")
        else:  # the policy goes on in this environment, if the two fit together
            base = base.model_copy(update={"environment": fresh.environment})
    kind = TASKS[args.task] if args.task else type(base) if base else ReachParameters
    if base is not None and kind is not type(base):
        raise EngineError("validation")
    values = (base or kind()).model_dump()
    for item in args.set:
        name, found, text = item.partition("=")
        if not found or name not in values or name in ("task", "environment"):
            raise EngineError("validation")
        values[name] = int(text) if type(values[name]) is int else float(text)
    return kind.model_validate(values)


def chosen(registry, text):
    """The version named by MODEL[/VERSION]."""
    model, _, version = text.partition("/")
    policy = registry.policy(UUID(model))
    if version:
        return registry.load(policy.model, version)
    return policy.best or policy.latest


def compiled(args, project, environments, identity):
    """The environment as it is now, frozen with the present revision of its scene."""
    definition = environments.load(identity)
    return environments.freeze(scene(args, project, definition.document), definition)


def scene(args, project, document):
    from ..api.endpoints.documents import Documents
    from ..bootstrap import make_worker

    if not (args.slai_root and args.worker_python and args.key_file):
        raise EngineError("validation")
    handle = head(project.validate(), document)
    if handle is None:
        raise EngineError("reference")
    settings = load_settings(user=args.user, project=args.project)
    documents = Documents(make_worker(project, settings, args.slai_root, args.worker_python, args.state_dir,
                                      args.key_file))
    try:
        return documents.compile(handle)[0]
    finally:
        documents.close()


@contextmanager
def lab(args, training=False):
    from ..api.endpoints.jobs import Lab
    from ..bootstrap import make_worker

    settings = load_settings(user=args.user, project=args.project)
    project = Project(args.project)
    try:
        out = Lab(project, lambda allowed: make_worker(
            project, settings, args.slai_root, args.worker_python, args.state_dir, args.key_file,
            lab=True, training=allowed), training=training or settings.training.enabled,
                  lanes=settings.training.lanes)
        try:
            yield out
        finally:
            out.close()
    finally:
        project.close()


def evaluation(found):
    return dict(controller=found.controller, split=found.split, episodes=len(found.scores),
                success=found.success, reward=found.reward, distance=found.distance)


def train(args):
    with lab(args, args.enable_training) as service:
        saved = chosen(service.registry, args.policy) if args.policy else None
        spec = TrainingSpec.preset(parameters(args, service, saved.spec.parameters if saved else None))
        changes = {k: v for k, v in dict(
            updates=args.updates, lanes=args.lanes, minutes=args.minutes, evaluate_every=args.evaluate_every,
            evaluation_episodes=args.evaluation_episodes).items() if v is not None}
        spec = TrainingSpec.model_validate({
            **spec.model_dump(), "learner": {**spec.learner.model_dump(), "seed": args.seed},
            "budget": Budget.model_validate({**spec.budget.model_dump(), **changes}).model_dump()})
        if not 1 <= args.repeats <= REPEATS or args.repeats > 1 and saved is not None:
            raise EngineError("validation")
        done = []
        for i in range(args.repeats):
            learner = spec.learner.model_copy(update={"seed": args.seed + i})
            job = follow(service, spec.model_copy(update={"learner": learner}),
                         args.name if args.repeats == 1 else f"{args.name}, seed {args.seed + i}", saved)
            if job.progress.state != "finished":
                break
            done.append(service.registry.policy(job.model))
        if len(done) > 1:
            found = across(done)
            say(event="repeated", runs=len(done), versions=list(found.versions), held_out_success=list(found.success),
                held_out_reward=list(found.reward))
    return 0


def follow(service, spec, name, saved=None):
    """Run one training job and report what it measures."""
    job = service.train(spec, name, model=saved.model if saved else None,
                        version=saved.checkpoint.version if saved else None)
    seen = [0, 0]

    def news():
        now = job.progress
        for p in now.points[seen[0]:]:
            say(event="update", **p.__dict__)
        for step, e in now.evaluations[seen[1]:]:
            say(event="evaluation", step=step, **evaluation(e))
        seen[:] = len(now.points), len(now.evaluations)

    try:
        while not job.join(0.5):
            news()
    except KeyboardInterrupt:
        job.stop()  # keeps what was learned. A second interrupt ends at once.
        job.join()
    news()
    now = job.progress
    if now.state == "failed":
        reason = service.why("learning.train")
        say(event="failed", message=now.message, **({"reason": reason} if reason else {}))
        raise EngineError("capability" if reason else "internal")
    say(event="result", state=now.state, model=str(job.model), version=now.best, seconds=now.seconds,
        updates=len(now.points), decisions=now.decisions, rejected=now.rejected, policy=now.policy.model_dump())
    return job


def experiment(args):
    with lab(args) as service:
        saved = chosen(service.registry, args.policy) if args.policy else None
        axis = None
        if args.axis:
            name, _, values = args.axis.partition("=")
            axis = Axis(name=name, values=tuple(float(v) for v in values.split(",")))
        controllers = tuple(c for c in args.controllers.split(",") if c)
        spec = ExperimentSpec(
            kind=args.kind, parameters=parameters(args, service, saved.spec.parameters if saved else None),
            controllers=(*(("policy",) if saved else ()), *controllers), axis=axis, seed=args.seed,
            episodes=args.episodes, policy=saved and PolicyVersion(
                model=saved.model, version=saved.checkpoint.version,
                parameter_hash=saved.checkpoint.policy.parameter_hash))
        job = service.experiment(spec, args.name)
        try:
            while not job.join(0.5):
                pass
        except KeyboardInterrupt:
            job.stop()
            job.join()
        now = job.status
        if now.state != "finished":
            say(event=now.state, message=now.message)
            raise EngineError("cancel" if now.state == "stopped" else "capability")
        for g in now.groups:
            say(event="group", label=g.label, controller=g.controller, provider=g.provider, episodes=len(g.scores),
                success=g.success, success_interval=list(g.success_interval), reward=g.reward, interval=list(g.interval),
                distance=g.distance, repeated=g.verified)
        for e in now.result.effects:
            say(event="effect", **e.model_dump())
        say(event="result", id=str(now.result.id), reproduced=now.result.verified, seconds=now.result.seconds)
    return 0


def play(args):
    with lab(args) as service:
        saved = chosen(service.registry, args.policy) if args.policy else None
        if (args.driver == "policy") != (saved is not None):
            raise EngineError("validation")
        job = service.policy(saved.model, saved.checkpoint.version) if saved else None
        try:
            game = Play(parameters(args, service, saved.spec.parameters if saved else None), HELD_OUT_SEEDS[args.seed],
                        args.driver, job)
            while not game.done:
                game.turn()
        finally:
            if job:
                job.stop()
        done = game.finish()
        service.game.add(done)
        say(event="result", driver=done.driver, actions=dict(game.decisions), **done.score.model_dump())
    return 0


def export(args):
    with lab(args) as service:
        saved = chosen(service.registry, args.policy)
        service.export_policy(saved.model, saved.checkpoint.version, args.file.absolute())
        say(event="exported", model=str(saved.model), version=saved.checkpoint.version, file=args.file.name)
    return 0


def bring(args):
    with lab(args, args.enable_training) as service:
        done = service.import_policy(args.file.absolute(), args.name)
        say(event="imported", model=str(done.record.model), version=done.record.checkpoint.version,
            confirmed=done.confirmed, episodes=done.episodes, exact=done.exact, equivalent=done.equivalent,
            ending=done.ending,
            results=[evaluation(e) for e in done.record.evaluations])
    return 0


def prune(args):
    with lab(args, args.enable_training) as service:
        gone = service.prune(UUID(args.policy.partition("/")[0]), args.keep)
        say(event="pruned", versions=gone)
    return 0


def environment(args):
    project = Project(args.project)
    try:
        store = Environments(args.project)
        if args.action == "list":
            rows, damaged = store.list()
            for d in rows:
                say(id=str(d.id), name=d.name, document=str(d.document), goal=d.goal.kind, actions=d.actions)
            for name in damaged:
                say(id=name, damaged=True)
        elif args.action == "draft":
            if args.document is None or args.file is None or args.file.exists():
                raise EngineError("validation")
            made = draft(scene(args, project, args.document), args.name)
            args.file.write_bytes(json.dumps(made.model_dump(mode="json"), indent=2).encode() + b"\n")
            say(event="drafted", id=str(made.id), file=args.file.name)
        elif args.action == "save":
            if args.file is None:
                raise EngineError("validation")
            made = Definition.model_validate_json(read_bytes(args.file.absolute()))
            store.save(made)
            say(event="saved", id=str(made.id), name=made.name)
        elif args.id is None:
            raise EngineError("validation")
        elif args.action == "remove":
            store.remove(args.id)
            say(event="removed", id=str(args.id))
        else:
            found = compiled(args, project, store, args.id)
            if not 1 <= args.episodes <= 200:
                raise EngineError("validation")
            results = [baseline(found.parameters(), name, "fixed", FIXED_SEEDS[:args.episodes])
                       for name in ("reference", "random")]
            say(event="checked", id=str(args.id), environment=found.key, task=found.task, notes=list(found.scene.notes),
                results=[evaluation(r) for r in results])
    finally:
        project.close()
    return 0


def policies(args):
    for p in Registry(args.project).policies():
        best = p.best
        for v in p.versions:
            results = [evaluation(e) for split in ("fixed", "held-out") for name in ("policy", "random", "reference")
                       if (e := measured(v, name, split))]
            say(model=str(p.model), name=p.name, version=v.checkpoint.version, best=v is best,
                task=task_key(v.spec.parameters), step=v.checkpoint.policy.step, episodes=v.checkpoint.policy.episodes,
                parameter_hash=v.checkpoint.policy.parameter_hash, results=results)
        for name in p.damaged:
            say(model=str(p.model), version=name, damaged=True)
    return 0


def reproduce(args):
    """Offline: only the native engine and the project files are needed."""
    project = Project(args.project)
    try:
        identity = project.manifest.project
    finally:
        project.close()
    failed = 0
    held = Environments(args.project)  # recorded environments can be repeated while this is held
    for name in held.damaged:
        failed += 1
        say(environment=name, damaged=True)
    evidence = Evidence(args.project)
    good, bad = evidence.all()
    for e in good:
        same = evidence.reproduce(e)
        failed += not same
        say(experiment=str(e.id), name=e.name, reproduced=bool(same), episodes=same.total, repeated=same.tried,
            exact=same.exact, equivalent=same.equivalent, ending=same.ending)
    for name in bad:
        failed += 1
        say(experiment=name, damaged=True)
    for i, r in enumerate(GameProject(args.project, identity).game.rounds):
        same = judge(r.score, repeat(r.parameters, r.score.seed, r.actions)) in ("exact", "ending")
        failed += not same
        say(round=i + 1, driver=r.driver, outcome=r.ended, reproduced=same)
    if failed:
        raise EngineError("asset")
    return 0


def evidence(args):
    """Offline, like `reproduce`."""
    Project(args.project).close()  # proves that it is one, and that nobody else holds it
    held, found = Environments(args.project), Evidence(args.project).all()[0]
    if args.action == "list":
        for e in found:
            say(id=str(e.id), name=e.name, kind=e.spec.kind, episodes=e.episodes, verified=e.verified, created=e.created)
        return 0
    if args.file is None:
        raise EngineError("validation")
    path = args.file.absolute()
    if args.action == "import":
        made, same = records.bring(args.project, held, path)
        say(event="imported", id=str(made.id), name=made.name, episodes=same.total, exact=same.exact,
            equivalent=same.equivalent, ending=same.ending)
        return 0
    chosen = next((e for e in found if e.id == args.id), None)
    if chosen is None:
        raise EngineError("reference")
    if path.exists():
        raise EngineError("conflict", reason="protected")
    records.export(chosen, held, path)
    say(event="exported", id=str(chosen.id), file=path.name)
    return 0


def main(argv):
    try:
        args = parser().parse_args(argv)
        return {"train": train, "experiment": experiment, "play": play, "policies": policies,
                "reproduce": reproduce, "export": export, "import": bring, "prune": prune,
                "environment": environment, "evidence": evidence}[args.command](args)
    except ValueError as exc:  # also a rejected contract
        raise EngineError("validation") from exc
