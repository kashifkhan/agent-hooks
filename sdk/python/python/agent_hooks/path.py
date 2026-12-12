# Copyright (c) Microsoft. All rights reserved.

"""``$target`` JSONPath subset: parse, resolve, apply transforms (§5.2).

Grammar per ``spec/draft/schema/path-grammar.abnf``: root + dot-member +
bracket-index + bracket-member only. Pure-Python port of
``sdk/rust/core/src/path.rs``; no nested path/key may create a new
member or extend an array — every intermediate and leaf segment must
already resolve, mirroring the Rust core exactly (no auto-vivification).
"""

from __future__ import annotations

import re
from typing import Any

from agent_hooks._marshal import normalize
from agent_hooks._types import HostError, HostErrorException

_ROOT_RE = re.compile(r"^\$(target|policy_target)")
_SEGMENT_RE = re.compile(
    r"""
    \.(?P<dot>[A-Za-z0-9_-]+)          # .member
  | \[(?P<idx>\d+)\]                   # [index]
  | \["(?P<bkt>[A-Za-z0-9_-]+)"\]      # ["member"]
    """,
    re.VERBOSE,
)


class PathError(HostErrorException):
    """A transform path failed to parse or resolve."""


def parse(path: str) -> list[str | int]:
    """Parse a §5.2 path into segments. Raises :class:`PathError`."""
    m = _ROOT_RE.match(path)
    if not m:
        raise PathError(
            HostError.TRANSFORM_TARGET_FORBIDDEN,
            f"path must be rooted at $target (got {path!r})",
        )
    pos = m.end()
    segs: list[str | int] = []
    while pos < len(path):
        sm = _SEGMENT_RE.match(path, pos)
        if not sm:
            raise PathError(HostError.TRANSFORM_INVALID, f"unparseable segment at {path[pos:]!r}")
        if sm.group("dot") is not None:
            segs.append(sm.group("dot"))
        elif sm.group("idx") is not None:
            segs.append(int(sm.group("idx")))
        else:
            segs.append(sm.group("bkt"))
        pos = sm.end()
    return segs


def _step(cur: Any, seg: str | int) -> Any:
    if isinstance(seg, str):
        if isinstance(cur, dict) and seg in cur:
            return cur[seg]
    elif isinstance(cur, list) and 0 <= seg < len(cur):
        return cur[seg]
    raise PathError(HostError.TRANSFORM_INVALID, f"segment {seg!r} did not resolve")


def resolve(target: Any, path: str) -> Any:
    """Return the value at ``path`` within ``target``."""
    cur = target
    for seg in parse(path):
        cur = _step(cur, seg)
    return cur


def apply(target: Any, path: str, value: Any) -> Any:
    """Return ``target`` with the value at ``path`` replaced by ``value``.

    Returns a new object; ``target`` is not mutated. When ``path`` is the
    bare root, ``value`` is returned directly. Every intermediate and
    leaf segment must already resolve in ``target`` — this never creates
    a new member or extends an array (§5.2: transforms replace, never
    grow, the target shape).
    """
    # §4.4 marshalling guard (fail closed on non-finite numbers), and a
    # deep copy so `target`/`value` are plain JSON containers (e.g.
    # tuples given for `target` become mutable lists) independent of
    # the caller's objects, matching the isolation the Rust core gives
    # for free by deserializing a fresh `Value` at the FFI boundary.
    # `normalize()` (agent_hooks._marshal) does this natively instead
    # of round-tripping through JSON text: a plain string/int/bool is
    # immutable, so it is returned by reference at zero cost instead of
    # being re-serialized and re-parsed character by character, which
    # used to dominate the cost of this function for large payloads.
    # `value` is only normalized into a fresh copy (and so only needs
    # `normalize` once) when it becomes the whole return value (bare
    # root); otherwise it is validated once and assigned by reference,
    # same as before. `target` is likewise validated by the single
    # `normalize` call its own copy already performs, instead of a
    # separate pass.
    segs = parse(path)
    normalize(value)
    if not segs:
        return normalize(value)
    out = normalize(target)
    cur = out
    for seg in segs[:-1]:
        cur = _step(cur, seg)
    last = segs[-1]
    if isinstance(last, str):
        if not (isinstance(cur, dict) and last in cur):
            raise PathError(HostError.TRANSFORM_INVALID, f"segment {last!r} did not resolve")
        cur[last] = value
    else:
        if not (isinstance(cur, list) and 0 <= last < len(cur)):
            raise PathError(HostError.TRANSFORM_INVALID, f"segment {last!r} did not resolve")
        cur[last] = value
    return out
