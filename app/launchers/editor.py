import sys

from ...bootstrap import main as launch


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    return launch(["editor", *args])


if __name__ == "__main__":
    raise SystemExit(main())
