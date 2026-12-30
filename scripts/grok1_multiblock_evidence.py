"""Strict JSON decoding for multiblock evidence before arm validation."""

from __future__ import annotations

import json
import math
from pathlib import Path


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {token}")
    return value


def read_evidence_json(path: Path) -> object:
    # parse_constant handles NaN and infinities, while valid JSON exponents
    # such as 1e999 can overflow only when converted to a float.
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_finite_float,
        parse_float=_finite_float,
    )
