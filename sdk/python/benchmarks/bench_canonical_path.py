# Copyright (c) Microsoft. All rights reserved.

"""Latency comparison: Rust-FFI-backed vs. pure-Python §10/§5.2 hot paths.

Measures the exact call shape each backend used at the real call sites
(``agent_hooks.emitter``/``agent_hooks.path``) before and after the pure-Python
port: the Rust path pays a ``json.dumps``/FFI-call/``json.loads`` round trip
per invocation; the pure-Python path operates on the in-memory value
directly. Payload sizes mirror ``sdk/rust/core/benches/emission.rs`` so the
budget in ARCHITECTURE.md's "Latency budget" section is comparable.

Run from the repository root (or anywhere, with the package importable):

    python sdk/python/benchmarks/bench_canonical_path.py

Requires the Rust extension to be built (``maturin develop``) for the "rust
(before)" column; without it, only the pure-Python numbers are printed.
"""

from __future__ import annotations

import json
import sys
import timeit
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from agent_hooks import canonical, path
from agent_hooks._marshal import dumps

try:
    from agent_hooks import _core

    _HAVE_RUST = True
except ImportError:
    _HAVE_RUST = False

_SIZES_KIB = (1, 100, 1024)
_REPEATS = 5


def _ctx_of(payload_bytes: int) -> dict[str, Any]:
    """The same context shape as Rust's ``benches/emission.rs::ctx_of``."""
    blob = "x" * payload_bytes
    return {
        "spec": "agent-hooks/0.1",
        "interception_point": "pre_tool_call",
        "timestamp": "2026-01-01T00:00:00Z",
        "sequence": 1,
        "agent": {"id": "a", "framework": "bench"},
        "session": {"id": "s"},
        "tool_call": {"id": "tc", "name": "t", "args": {"blob": blob}},
        "target": {"blob": blob},
    }


def _seconds_per_call(fn) -> float:
    """Best-of-``_REPEATS`` seconds/call; ``autorange`` picks an iteration
    count that runs for at least ~0.2s so timer overhead is negligible."""
    timer = timeit.Timer(fn)
    number, _ = timer.autorange()
    return min(timer.timeit(number) for _ in range(_REPEATS)) / number


def _fmt(seconds: float) -> str:
    if seconds < 1e-6:
        return f"{seconds * 1e9:8.1f} ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:8.1f} us"
    return f"{seconds * 1e3:8.1f} ms"


def _row(label: str, rust: float | None, python: float) -> str:
    if rust is None:
        return f"  {label:<28} {'(skipped)':>11}   {_fmt(python)}   {'n/a':>8}"
    speedup = rust / python
    return f"  {label:<28} {_fmt(rust)}   {_fmt(python)}   {speedup:7.2f}x"


def _bench_canonical_json(payload_bytes: int) -> tuple[float | None, float]:
    ctx = _ctx_of(payload_bytes)
    rust = _seconds_per_call(lambda: _core.canonical_json(dumps(ctx))) if _HAVE_RUST else None
    python = _seconds_per_call(lambda: canonical.canonical_json(ctx))
    return rust, python


def _bench_context_identity(payload_bytes: int) -> tuple[float | None, float]:
    ctx = _ctx_of(payload_bytes)
    rust = _seconds_per_call(lambda: _core.context_identity(dumps(ctx))) if _HAVE_RUST else None
    python = _seconds_per_call(lambda: canonical.context_identity(ctx))
    return rust, python


def _bench_path_apply(payload_bytes: int) -> tuple[float | None, float]:
    target = {"blob": "x" * payload_bytes}
    value = "y" * payload_bytes
    rust = (
        _seconds_per_call(
            lambda: json.loads(_core.apply_transform(dumps(target), "$target.blob", dumps(value)))
        )
        if _HAVE_RUST
        else None
    )
    python = _seconds_per_call(lambda: path.apply(target, "$target.blob", value))
    return rust, python


def main() -> int:
    groups = (
        ("canonical_json", _bench_canonical_json),
        ("context_identity", _bench_context_identity),
        ("path.apply", _bench_path_apply),
    )
    print(f"{'benchmark':<30} {'rust (before)':>11}   {'python (after)':>11}   {'speedup':>8}")
    for name, fn in groups:
        print(f"{name}:")
        for kib in _SIZES_KIB:
            rust, python = fn(kib * 1024)
            print(_row(f"{kib} KiB", rust, python))
    if not _HAVE_RUST:
        print("\nagent_hooks._core not built (run `maturin develop`) — rust column skipped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
