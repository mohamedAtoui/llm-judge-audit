"""On disk response cache.

A re-run of the same audit must cost nothing. The key covers everything that
could change a response, so a cache hit is always a response the model would
have given for that exact request.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def request_key(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Cache:
    """Flat directory of JSON files, one per request.

    `read_enabled` is False under --no-cache: the run still writes, so a bypassed
    run leaves the cache warm for the next one.
    """

    def __init__(self, directory: str | Path, read_enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.read_enabled = read_enabled
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.read_enabled:
            return None
        path = self._path(key)
        if not path.exists():
            self.misses += 1
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A truncated file from an interrupted run is a miss, not a crash.
            self.misses += 1
            return None
        self.hits += 1
        return value

    def set(self, key: str, value: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"
