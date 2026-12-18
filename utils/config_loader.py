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
from .engine_helpers import digest, parse, read_bytes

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

    @staticmethod
    def resolve(path):
        try:
            return (DEFAULT_CONFIG_PATH.parent / path).resolve()
        except (ValueError, RuntimeError, OSError) as exc:
            raise EngineError("configuration", "resolve") from exc

    def load(self, path, *, force_reload=False, cache_ttl=DEFAULT_CACHE_TTL_SECONDS):
        if (type(cache_ttl) not in (int, float) or not 0 <= cache_ttl < float("inf")
                or type(force_reload) is not bool):
            raise EngineError("configuration")
        path = self.resolve(path)
        with self._lock:
            raw = read_bytes(path)
            stamp = digest(raw)
            previous = self._entries.get(path)
            now = time.monotonic()
            if (not force_reload and previous and previous.fingerprint == stamp
                    and (not cache_ttl or now - previous.start < cache_ttl)):
                return deepcopy(previous.data)
            data = parse(raw, json_only=path.suffix.lower() == ".json")
            if "__config_path__" in data:
                raise EngineError("configuration")
            data["__config_path__"] = str(path)
            if len(self._entries) >= 64 and path not in self._entries:
                self._entries.pop(next(iter(self._entries)))
            self._entries[path] = _Snapshot(stamp, now, data, time.time(), path.stat().st_mtime_ns, len(raw))
            return deepcopy(data)

    def cache_info(self, path):
        with self._lock:
            entry = self._entries.get(self.resolve(path))
            if not entry:
                return ConfigCacheInfo(None, None, None, None, None, False)
            return ConfigCacheInfo(str(path), entry.mtime, entry.size, entry.loaded,
                                   time.monotonic() - entry.start, True)


_CONFIG_BINDING = ConfigBinding(DEFAULT_CONFIG_PATH, repository=_Repository())


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    return _CONFIG_BINDING.repository.resolve(DEFAULT_CONFIG_PATH if config_path is None else config_path)


def load_global_config(config_path: str | Path | None = None, *, force_reload: bool = False,
                       cache_ttl: float = DEFAULT_CACHE_TTL_SECONDS) -> dict[str, Any]:
    return _CONFIG_BINDING.load(resolve_config_path(config_path), force_reload=force_reload,
                                cache_ttl=cache_ttl)


def reload_config(config_path: str | Path | None = None) -> dict[str, Any]:
    return _CONFIG_BINDING.reload(resolve_config_path(config_path))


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
