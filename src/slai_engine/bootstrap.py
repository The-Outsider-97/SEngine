"""Sole composition root for installed CLI and launchers."""

import argparse
import logging
import signal
import subprocess
import sys
import threading
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path

from .api.contracts.requests import Control, Distance
from .api.contracts.responses import schema_bytes
from .commands import lab
from .integrations.slai.client import State, Worker
from .projects.project_manager import Project
from .settings import load_settings
from .utils.config_loader import DEFAULT_CONFIG_PATH, resolve_config_path
from .utils.engine_errors import EngineError, classify, diagnostic_source
from .utils.engine_helpers import atomic_write, canonical_bytes, digest
from .utils.model_loader import verify_models
from .utils.temp_loader import load_template


def make_worker(project, settings, root, python, state_dir, key, *, edit_documents=False, lab=False,
                training=False):
    """One worker per project, with private state outside the project by default."""
    identity = {"root": str(project.root), "project": str(project.manifest.project)}
    state = state_dir or Path.home() / ".sengine" / "workers" / digest(canonical_bytes(identity))
    if lab:  # Governance keeps exclusive state, so the lab process has its own beside the other
        state = state.with_name(state.name + "-lab")
    return Worker(project, settings, root, python, state, key, edit_documents=edit_documents, lab=lab,
                  training=training)


@contextmanager
def application(*, root, python, state_dir, key, edit_documents=False, **options):
    with ExitStack() as stack:
        settings = load_settings(**options)
        logger = logging.getLogger("sengine")
        stack.callback(logger.setLevel, logger.level)
        logger.setLevel(settings.engine.log_level)
        if not logger.hasHandlers():
            handler = logging.StreamHandler()
            stack.callback(handler.close)
            stack.callback(logger.removeHandler, handler)
            logger.addHandler(handler)
        if not options.get("project"):
            raise EngineError("project")
        project = Project(options["project"])
        stack.callback(project.close)
        worker = make_worker(
            project, settings, root, python, state_dir, key, edit_documents=edit_documents
        )
        stack.callback(worker.stop)
        worker.start()
        yield worker


def runtime(command, options, worker_options, ticks=None):
    if command in {"player", "simulation", "runtime"}:
        from .simulation.scenario import drop, observation

        dt = load_settings(**options).simulation.step_seconds
        if not 0.0001 <= dt <= 0.05 or ticks is not None and not 1 <= ticks <= 10000:
            raise EngineError("validation")
        world = drop(dt=dt)
        world.start()
        result = world.step(world.snapshot().stamp, 60 if ticks is None else ticks)
        print(
            canonical_bytes(
                dict(intelligence=False, fixture="drop", dt=dt, **observation(result))
            ).decode()
        )
        return 0
    if command == "editor":
        from .editor.launchers.editor import start

        return start(worker_options, options)
    if command == "version":
        print(canonical_bytes(dict(version=version("sengine"), protocol=1)).decode())
        return 0
    if command == "schema":
        print(schema_bytes().decode())
        return 0
    if command == "services":
        from .api.contracts.services import SERVICES, VERSION

        print(canonical_bytes(dict(version=VERSION, services=[s.describe() for s in SERVICES.values()])).decode())
        return 0
    if command == "create":
        if not options["project"]:
            raise EngineError("project")
        project = Project.create(options["project"])
        try:
            print(canonical_bytes(project.validate().model_dump(mode="json")).decode())
        finally:
            project.close()
        return 0
    if command not in {"health", "worker", "smoke"}:
        raise EngineError("validation" if command else "capability")
    with application(**worker_options, **options) as worker:
        report = worker.report.model_dump(mode="json")
        report["scope"] = worker.scope.model_dump(mode="json")
        report["ok"] = worker.state == State.READY
        if report["ok"] and command == "smoke":
            query = Distance(
                op="spatial.distance", source=(0.0, 0.0, 0.0), target=(3.0, 4.0, 0.0)
            )
            result = worker.call(query)
            if result.distance != 5.0:
                raise EngineError("native")
            report.update(
                input=query.model_dump(mode="json"),
                result=result.model_dump(mode="json"),
                request=str(worker.last_request),
            )
            try:
                worker.call(Control(op="learning.train"))
            except EngineError as exc:
                if exc.code != "permission":
                    raise
                report["denied"] = exc.envelope()
            else:
                raise EngineError("authority")
        if command == "worker" and report["ok"]:
            print(canonical_bytes(report).decode(), flush=True)
            while True:
                # Windows runs signal handlers only between waits, so keep each one short.
                for _ in range(60):
                    try:
                        worker.process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
                    raise EngineError("transport")
                worker.call(Control(op="health"))
    print(canonical_bytes(report).decode())
    return 0 if report["ok"] else 3


def main(argv=None):
    if threading.current_thread() != threading.main_thread():
        return run(argv)

    def cancel(*_):
        raise KeyboardInterrupt

    # Windows cannot deliver SIGTERM, so a console supervisor sends Ctrl+Break instead.
    names = [getattr(signal, n) for n in ("SIGTERM", "SIGBREAK") if hasattr(signal, n)]
    previous = {name: signal.signal(name, cancel) for name in names}
    try:
        return run(argv)
    finally:
        for name, handler in previous.items():
            signal.signal(name, handler)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise EngineError("validation")


def run(argv=None):
    parser = Parser(prog="sengine", allow_abbrev=False)
    parser.add_argument(
        "command",
        nargs="?",
        help="validate, version, schema, services, create, health, smoke, worker, player or editor. "
        "train, experiment, play, policies, reproduce, export, import, prune, environment and evidence have their own --help",
    )
    for flag in ("slai-root", "worker-python", "state-dir", "key-file"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--user", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--log-level")
    parser.add_argument("--step-seconds")
    parser.add_argument("--ticks", type=int)
    parser.add_argument("--play", metavar="ENVIRONMENT", help="with editor and --project: start this game, by name or id")
    parser.add_argument("--report", type=Path, help="Absolute receipt output path")
    parser.add_argument(
        "--template", type=Path, help="Validate an absolute data template path"
    )
    parser.add_argument(
        "--model-manifest",
        type=Path,
        help="Verify model files against an absolute JSON manifest",
    )
    try:
        words = sys.argv[1:] if argv is None else list(argv)
        if words[:1] and words[0] in lab.COMMANDS:
            return lab.main(words)
        args = vars(parser.parse_args(argv))
        command = args.pop("command")
        worker_options = dict(
            root=args.pop("slai_root"),
            python=args.pop("worker_python"),
            state_dir=args.pop("state_dir"),
            key=args.pop("key_file"),
        )
        ticks = args.pop("ticks")
        if ticks is not None and command not in {"player", "simulation", "runtime"}:
            raise EngineError("validation")
        game = args.pop("play")
        if game is not None:
            if command != "editor" or args["project"] is None:
                raise EngineError("validation")
            args["play"] = game
        report = args.pop("report")
        template = args.pop("template")
        manifest = args.pop("model_manifest")
        if command != "validate":
            if report or template or manifest:
                raise EngineError("validation")
            return runtime(command, args, worker_options, ticks)
        receipt = load_settings(**args).receipt()
        protected = []
        if args["project"] is not None:
            project_file = args["project"] / "project.json"
            if project_file.exists() or project_file.is_symlink():
                opened = Project(args["project"])
                try:
                    receipt["project"] = str(opened.validate().project)
                    protected.append(project_file)
                finally:
                    opened.close()
        if template is not None:
            with diagnostic_source("template"):
                load_template(template.name, root=template.parent)
            protected.append(template)
            receipt["template_validated"] = True
        if manifest is not None:
            models = verify_models(manifest)
            protected.append(manifest)
            protected.extend(model.path for model in models)
            receipt["models_verified"] = len(models)
        payload = canonical_bytes(receipt)
        if report is not None:
            if args["user"] is not None:
                protected.append(resolve_config_path(args["user"]))
            if args["project"] is not None:
                protected.append(args["project"] / "sengine.yaml")
            if not report.is_absolute():
                raise EngineError("configuration", "write")
            if report.is_symlink() or report.resolve().is_relative_to(
                DEFAULT_CONFIG_PATH.parent
            ):
                raise EngineError("permission", "write")
            with diagnostic_source("report"):
                atomic_write(report, payload + b"\n", protected=protected)
        print(payload.decode())
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        failure = classify(exc)
        logging.getLogger("sengine").error(
            "%s", canonical_bytes(failure.envelope()).decode()
        )
        return failure.exit_code
