"""Data-only templates. Callers explicitly select a trusted template directory."""
from pathlib import Path

from .config_loader import create_binding
from .engine_errors import EngineError, classify
from .engine_helpers import project_path, read_bytes

_STRUCTURED = {".json", ".yml", ".yaml"}
_TEXT = {".txt", ".md"}
# Independent eviction and clear scope, with the same bounded reader as settings.
_TEMPLATES = create_binding(Path(__file__).resolve().parent)


def resolve_template_path(name: str, *, root: Path) -> Path:
    path = project_path(root, name, file=True)
    if path.suffix.lower() not in _STRUCTURED | _TEXT:
        raise EngineError("reference", "resolve")
    return path


def list_templates(*, root: Path) -> tuple[str, ...]:
    """List direct children in stable order without following symbolic links."""
    if not isinstance(root, Path) or not root.is_absolute():
        raise EngineError("reference", "resolve")
    try:
        return tuple(sorted(p.name for p in root.iterdir()
                            if p.suffix.lower() in _STRUCTURED | _TEXT
                            and not p.is_symlink() and p.is_file()))
    except OSError as exc:
        raise classify(exc, "read") from exc


def load_template(name: str, *, root: Path, structured: bool | None = None,
                  force_reload: bool = False) -> dict | str:
    """Parse mappings by default for YAML/JSON. Never evaluate text as code."""
    path = resolve_template_path(name, root=root)
    if type(force_reload) is not bool or (structured is not None and type(structured) is not bool):
        raise EngineError("validation")
    if structured is None:
        structured = path.suffix.lower() in _STRUCTURED
    if structured:
        if path.suffix.lower() not in _STRUCTURED:
            raise EngineError("reference", "parse")
        data = _TEMPLATES.load(path, force_reload=force_reload)
        del data["__config_path__"]
        return data
    try:
        text = read_bytes(path).decode("utf-8")
    except UnicodeError as exc:
        raise EngineError("asset", "parse") from exc
    if not text.strip() or "\x00" in text:
        raise EngineError("asset", "parse")
    return text


def clear_template_cache() -> None:
    _TEMPLATES.clear()
