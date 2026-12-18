"""Structured validation without starting a runtime."""
import argparse
import logging
from pathlib import Path
import sys

from .settings import load_settings
from .utils.config_loader import DEFAULT_CONFIG_PATH, resolve_config_path
from .utils.model_loader import verify_models
from .utils.temp_loader import load_template
from .utils.engine_errors import EngineError, classify, diagnostic_source
from .utils.engine_helpers import atomic_write, canonical_bytes


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise EngineError("validation")


def main(argv=None):
    parser = Parser(prog="sengine", allow_abbrev=False)
    parser.add_argument("command", nargs="?")
    parser.add_argument("--user", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--log-level")
    parser.add_argument("--step-seconds")
    parser.add_argument("--report", type=Path, help="Absolute receipt output path")
    parser.add_argument("--template", type=Path, help="Validate an absolute data template path")
    parser.add_argument("--model-manifest", type=Path, help="Verify model files against an absolute JSON manifest")
    try:
        args = vars(parser.parse_args(argv))
        command = args.pop("command")
        if command != "validate":
            raise EngineError("capability" if command is None else "validation")
        report = args.pop("report")
        template = args.pop("template")
        manifest = args.pop("model_manifest")
        receipt = load_settings(**args).receipt()
        protected = []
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
            if report.is_symlink() or report.resolve().is_relative_to(DEFAULT_CONFIG_PATH.parent):
                raise EngineError("permission", "write")
            with diagnostic_source("report"):
                atomic_write(report, payload + b"\n", protected=protected)
        print(payload.decode())
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        failure = classify(exc)
        logging.getLogger("sengine").error("%s", canonical_bytes(failure.envelope()).decode())
        return failure.exit_code


if __name__ == "__main__":
    sys.exit(main())
