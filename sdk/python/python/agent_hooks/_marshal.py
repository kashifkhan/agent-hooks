# Copyright (c) Microsoft. All rights reserved.

"""FFI marshalling guard (§4.4, §10.2).

Every context/verdict value crossing into ``agent_hooks._core`` is
serialized through :func:`dumps`, which sets ``allow_nan=False`` so a
non-finite number (``nan``/``inf``) raises :class:`ValueError` at the
boundary instead of leaking Python's non-standard ``NaN`` literal into
wire JSON. The emitter maps that failure to a fail-closed
``host_error:context_invalid`` deny (§10.2: fail closed, never
normalize).
"""

from __future__ import annotations

import json
import math
from typing import Any


def dumps(obj: Any) -> str:
    """``json.dumps`` restricted to RFC 8259 JSON (no NaN/Infinity)."""
    return json.dumps(obj, allow_nan=False)


def normalize(obj: Any) -> Any:
    """Rebuild ``obj`` using only JSON-native containers (``dict``/
    ``list``), raising the same way :func:`dumps` would, without a
    JSON-text round trip.

    Used where a caller-returned value (e.g. an interceptor's wire
    dict) needs the same normalization crossing the old FFI boundary
    gave for free — an arbitrary sequence type (``tuple``, etc.)
    becomes a ``list`` and a non-finite float or non-serializable
    value fails closed — but the value is small enough (a verdict, not
    a multi-megabyte context) that building and reparsing JSON text is
    pure overhead. Dict keys are assumed to already be ``str`` (every
    wire shape in this package requires that); unlike ``json.dumps``,
    a non-``str`` key is not silently coerced.
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("Out of range float values are not JSON compliant")
        return obj
    if isinstance(obj, dict):
        return {k: normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
