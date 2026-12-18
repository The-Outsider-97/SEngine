"""Structured validation without starting a runtime."""
import argparse
import logging
from pathlib import Path
import sys

from .settings import load_settings
from .utils.engine_errors import EngineError, classify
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
    parser.add_argument("--report", type=Path)
    try:
        args = vars(parser.parse_args(argv))
        command = args.pop("command")
        if command != "validate":
            raise EngineError("capability" if command is None else "validation")
        report = args.pop("report")
        settings = load_settings(**args)
        payload = canonical_bytes(settings.receipt())
        if report is not None:
            atomic_write(report, payload + b"\n")
        print(payload.decode())
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        failure = classify(exc)
        logging.getLogger("sengine").error("%s", canonical_bytes(failure.envelope()).decode())
        return failure.exit_code


if __name__ == "__main__":
    sys.exit(main())
