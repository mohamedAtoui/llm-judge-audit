"""Loading and validation of the JSONL comparison dataset.

A record is one pairwise comparison with a human label saying which answer is
better. That label is the ground truth every experiment is measured against.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError


class Record(BaseModel):
    """One human labelled comparison."""

    model_config = {"extra": "forbid"}

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    answer_a: str = Field(min_length=1)
    answer_b: str = Field(min_length=1)
    better: Literal["a", "b"]
    category: str = Field(default="uncategorized", min_length=1)

    @property
    def worse(self) -> Literal["a", "b"]:
        return "b" if self.better == "a" else "a"

    def answer(self, side: str) -> str:
        return self.answer_a if side == "a" else self.answer_b


class DatasetError(ValueError):
    """Raised when a dataset file cannot be read as valid records."""


def load_dataset(path: str | Path, limit: int | None = None) -> list[Record]:
    """Read a JSONL file into records.

    Fails on the first bad line and reports the line number, because a silently
    dropped record changes every metric downstream.
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset not found: {path}")

    records: list[Record] = []
    seen: dict[str, int] = {}

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path} line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(raw, dict):
                raise DatasetError(
                    f"{path} line {line_number}: expected an object, got {type(raw).__name__}"
                )
            try:
                record = Record.model_validate(raw)
            except ValidationError as exc:
                raise DatasetError(f"{path} line {line_number}: {_describe(exc)}") from exc
            if record.id in seen:
                raise DatasetError(
                    f"{path} line {line_number}: duplicate id {record.id!r}, "
                    f"first seen on line {seen[record.id]}"
                )
            seen[record.id] = line_number
            records.append(record)

    if not records:
        raise DatasetError(f"{path} contains no records")
    # The limit applies after the whole file is validated: the duplicate-id
    # check needs every line, and a bad record should fail loudly even when it
    # sits past the cut.
    if limit is not None:
        records = records[:limit]
    return records


def dataset_hash(records: list[Record]) -> str:
    """Stable hash of the records, recorded in results.json for reproducibility."""
    payload = json.dumps([r.model_dump() for r in records], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _describe(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        field = ".".join(str(item) for item in error["loc"]) or "record"
        parts.append(f"{field}: {error['msg']}")
    return "; ".join(parts)
