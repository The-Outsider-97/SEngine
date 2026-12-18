"""Simulation Agent configuration facade with a bounded engine repository."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Mapping

from slai_engine import configs
from slai_engine._configuration import (
    DEFAULT_CACHE_TTL_SECONDS, ConfigBinding, ConfigCacheInfo, ConfigRepository,
)
from .engine_errors import EngineError
from .engine_helpers import digest, parse, read_snapshot

CACHE_LIMIT = 64
DEFAULT_CONFIG_PATH = Path(configs.__file__).resolve().with_name("engine.yaml")


@dataclass(frozen=True)
class _Snapshot:
    fingerprint: str
    start: float
    data: dict[str, Any]
    loaded: float
    mtime: int
    size: int


class _Repository(ConfigRepository):
    """Check actual bytes on every access. Never reopen a prevalidated pathname."""

    def __init__(self):
        super().__init__()
        self.hits = self.misses = self.evictions = 0

    @staticmethod
    def resolve(path):
        try:
            selected = DEFAULT_CONFIG_PATH.parent / path
            if selected.is_symlink():
                raise EngineError("permission", "resolve")
            return selected.resolve()
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            raise EngineError("configuration", "resolve") from exc

    def load(self, path, *, force_reload=False, cache_ttl=DEFAULT_CACHE_TTL_SECONDS):
        if (type(cache_ttl) not in (int, float) or not 0 <= cache_ttl < float("inf")
                or type(force_reload) is not bool):
            raise EngineError("configuration")
        path = self.resolve(path)
        with self._lock:
            previous = self._entries.pop(path, None)
            raw, mtime = read_snapshot(path)
            stamp = digest(raw)
            now = time.monotonic()
            if (not force_reload and previous and previous.fingerprint == stamp
                    and (not cache_ttl or now - previous.start < cache_ttl)):
                self.hits += 1
                self._entries[path] = _Snapshot(stamp, previous.start, previous.data,
                                                previous.loaded, mtime, len(raw))
                return deepcopy(previous.data)
            self.misses += 1
            data = parse(raw, json_only=path.suffix.lower() == ".json")
            if "__config_path__" in data:
                raise EngineError("configuration")
            data["__config_path__"] = str(path)
            if len(self._entries) >= CACHE_LIMIT:
                self.evictions += 1
                self._entries.pop(next(iter(self._entries)))
            self._entries[path] = _Snapshot(stamp, now, data, time.time(), mtime, len(raw))
            return deepcopy(data)

    def cache_info(self, path):
        with self._lock:
            entry = self._entries.get(path)
            if not entry:
                return ConfigCacheInfo(None, None, None, None, None, False)
            return ConfigCacheInfo(str(path), entry.mtime, entry.size, entry.loaded,
                                   time.monotonic() - entry.start, True)


class _EngineBinding(ConfigBinding):
    """One private engine repository, so clear and eviction have identical scope."""

    def load(self, config_path=None, *, force_reload=False, cache_ttl=DEFAULT_CACHE_TTL_SECONDS):
        with self._lock:
            try:
                return super().load(config_path, force_reload=force_reload, cache_ttl=cache_ttl)
            finally:
                # The upstream binding otherwise remembers every path, even failed reads.
                self._known_paths.intersection_update(self.repository._entries)

    def clear(self):
        with self._lock:
            self.repository.clear()
            self._known_paths.clear()
            self._last_path = self.default_path
            self.repository.hits = self.repository.misses = self.repository.evictions = 0

    def cache_info(self):
        with self._lock:
            repo = self.repository
            return dict(super().cache_info(), entries=len(repo._entries), limit=CACHE_LIMIT,
                        hits=repo.hits, misses=repo.misses, evictions=repo.evictions)


def create_binding(default_path: Path) -> ConfigBinding:
    """Isolate cache lifetime while sharing parsing, limits and agent semantics."""
    return _EngineBinding(default_path, repository=_Repository())


_CONFIG_BINDING = create_binding(DEFAULT_CONFIG_PATH)


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    return _CONFIG_BINDING.repository.resolve(DEFAULT_CONFIG_PATH if config_path is None else config_path)


def load_global_config(config_path: str | Path | None = None, *, force_reload: bool = False,
                       cache_ttl: float = DEFAULT_CACHE_TTL_SECONDS) -> dict[str, Any]:
    return _CONFIG_BINDING.load(config_path, force_reload=force_reload, cache_ttl=cache_ttl)


def reload_config(config_path: str | Path | None = None) -> dict[str, Any]:
    return _CONFIG_BINDING.reload(config_path)


def clear_config_cache() -> None:
    _CONFIG_BINDING.clear()


def get_config_cache_info() -> dict[str, Any]:
    return _CONFIG_BINDING.cache_info()


def get_config_section(section_name: str, config: Mapping[str, Any] | None = None, *,
                       config_path: str | Path | None = None,
                       default: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(section_name, str) or not section_name.strip():
        raise ValueError("section_name must be a non-empty string")
    return _CONFIG_BINDING.section(section_name.strip(), config=config,
                                   config_path=config_path, default=default)


__all__ = ["DEFAULT_CACHE_TTL_SECONDS", "DEFAULT_CONFIG_PATH", "resolve_config_path",
           "load_global_config", "reload_config", "clear_config_cache",
           "get_config_cache_info", "get_config_section"]
