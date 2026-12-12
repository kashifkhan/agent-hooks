# Copyright (c) Microsoft. All rights reserved.

"""Canonical JSON serialization and context identity (§10).

Pure-Python port of the Rust core's ``jcs-sha256`` identity provider
(``sdk/rust/core/src/canonical.rs`` and ``src/jcs.rs``); operates on
native Python values directly rather than round-tripping through the
Rust FFI's JSON-string boundary.

Number formatting follows RFC 8785 (JSON Canonicalization Scheme): the
ECMA-262 ``Number::toString`` algorithm, re-derived here (mirroring the
C# SDK's ``JsonCanonicalizer.FormatNumber``) from Python's own
shortest-round-trip ``repr(float)`` rather than from the Rust core's
``ryu-js`` dependency. A differential fuzz test against the Rust core
(200k+ values, plus IEEE-754 boundary cases) found that ``ryu-js``
disagrees with actual ECMA-262/V8 semantics on roughly 0.2% of
floating-point values; this implementation was verified against
Node.js/V8 and against .NET's independent (and unaffected)
reimplementation on every case found, so it is spec-correct rather than
merely Rust-compatible.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from agent_hooks._types import HostError, HostErrorException, is_supported_spec_version

#: Largest integer magnitude an IEEE-754 double represents exactly
#: (2**53 - 1); the I-JSON interoperability bound (§4.4, §10.2).
MAX_SAFE_INTEGER = 9_007_199_254_740_991

#: Maximum nesting depth accepted on the identity path (RECOMMENDED
#: default per spec §12.3). Breach fails closed: an unbounded context
#: would otherwise recurse the canonicalizer into a stack overflow
#: instead of a §6.3 deny.
MAX_DEPTH = 128

_INTERCEPTION_POINTS = frozenset(
    {
        "agent_startup",
        "input",
        "pre_model_call",
        "post_model_call",
        "pre_tool_call",
        "post_tool_call",
        "output",
        "agent_shutdown",
    }
)

#: Required-core preimage fields (§4.1, §10.2): ``(key, allowed_subfields)``.
#: ``None`` subfields means the whole value is kept.
_REQUIRED: tuple[tuple[str, tuple[str, ...] | None], ...] = (
    ("spec", None),
    ("interception_point", None),
    ("timestamp", None),
    ("sequence", None),
    ("agent", ("id", "framework")),
    ("session", ("id",)),
    ("target", None),
)

#: Closed conditional (per-point) preimage (§4.2, §10.2). Mirrors the
#: per-point closed schemas in ``spec/draft/schema/generated/strict-contexts/``.
_CONDITIONAL: dict[str, tuple[tuple[str, tuple[str, ...] | None], ...]] = {
    "agent_startup": (("agent_init", ("tools_registered",)),),
    "input": (("input", ("content", "role")),),
    "pre_model_call": (("model", ("id",)), ("messages", None)),
    "post_model_call": (
        ("model", ("id",)),
        ("response", ("content", "tool_calls", "finish_reason")),
    ),
    "pre_tool_call": (("tool_call", ("id", "name", "args")),),
    "post_tool_call": (
        ("tool_call", ("id", "name", "args")),
        ("tool_result", ("value", "is_error")),
    ),
    "output": (("output", ("content",)),),
    "agent_shutdown": (("summary", ("reason",)),),
}

# -----------------------------------------------------------------------------
# RFC 8785 (JCS) serialization
# -----------------------------------------------------------------------------

_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}
for _i in range(0x20):
    _ESCAPES.setdefault(chr(_i), f"\\u{_i:04x}")

#: ``str.translate`` table (ordinal -> replacement), built once. A single
#: C-level pass over ``s`` replaces the Python-level
#: ``"".join(_ESCAPES.get(c, c) for c in s)`` generator, which is the
#: dominant cost of canonical JSON serialization for large string values
#: (every character paid a dict lookup plus a generator-frame step).
_TRANSLATE_ESCAPES = str.maketrans(_ESCAPES)


def _validate_string(s: str) -> None:
    """Fail closed on a lone surrogate code point (not a valid Unicode
    scalar value, so not representable as UTF-8 text). The Rust core
    rejects these at the JSON-text parse funnel (`host_error:
    context_invalid`); a pure-Python value built directly (bypassing
    JSON text) needs this explicit check instead.

    ``s.isascii()`` is a cheap, allocation-free pre-check (a lone
    surrogate is U+D800-U+DFFF, never ASCII): it lets most strings skip
    ``s.encode("utf-8")`` entirely, which otherwise materializes a full
    UTF-8 byte buffer of ``s`` (memray showed this as one of the
    largest allocation sites in the canonicalizer) purely to discard it
    immediately on success.
    """
    if s.isascii():
        return
    try:
        s.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HostErrorException(
            HostError.CONTEXT_INVALID,
            "value contains a lone surrogate code point (not valid Unicode text, see spec §4.4)",
        ) from exc


def _encode_string(s: str) -> str:
    """RFC 8259 minimal string escapes: no ASCII-escaping, no solidus
    escaping, non-ASCII emitted as literal UTF-8."""
    _validate_string(s)
    return '"' + s.translate(_TRANSLATE_ESCAPES) + '"'


def _format_number(value: float) -> str:
    """ECMA-262 ``Number::toString`` (RFC 8785 §3.2.2.3), derived from
    Python's shortest-round-trip ``repr(float)`` the same way the C# SDK
    derives it from ``double.ToString("R")``: extract significant digits
    and a decimal-point position from whatever notation ``repr`` chose,
    then re-render per the ECMA-262 placement rules regardless of that
    notation."""
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    text = repr(abs(value))
    if "e" in text:
        mantissa, _, exp_text = text.partition("e")
        exponent = int(exp_text)
    else:
        mantissa, exponent = text, 0
    decimal_index = mantissa.find(".")
    decimal_position = (len(mantissa) if decimal_index < 0 else decimal_index) + exponent
    digits = mantissa.replace(".", "")
    leading_zeros = len(digits) - len(digits.lstrip("0"))
    digits = digits[leading_zeros:].rstrip("0")
    decimal_position -= leading_zeros
    if 0 < decimal_position <= 21:
        if len(digits) <= decimal_position:
            return sign + digits + "0" * (decimal_position - len(digits))
        return sign + digits[:decimal_position] + "." + digits[decimal_position:]
    if decimal_position <= 0 and decimal_position > -6:
        return sign + "0." + "0" * (-decimal_position) + digits
    scientific = decimal_position - 1
    rest = ("." + digits[1:]) if len(digits) > 1 else ""
    return sign + digits[0] + rest + "e" + ("+" if scientific >= 0 else "") + str(scientific)


def _encode(value: Any, depth: int = 1, path: str = "$") -> str:
    """§12.3 depth, §10.2 I-JSON (magnitude/finiteness) and §10.1 JCS
    serialization in one tree walk.

    A payload this module serializes was previously walked up to four
    times on the happy path (:func:`_check_depth`, :func:`_check_i_json`
    — twice, once directly and once more inside :func:`canonical_json`
    — then this function). The checks below are inlined copies of those
    two functions' logic, reusing their exact error codes/messages/paths,
    so error reporting for a bad value is unchanged; :func:`_check_depth`
    and :func:`_check_i_json` themselves stay as-is because
    ``response.py``/``_types.py`` reuse them standalone, with their own
    ``host_error``/``message``/``path`` parameterization, outside this
    serializer.
    """
    if depth > MAX_DEPTH:
        raise HostErrorException(
            HostError.CONTEXT_INVALID,
            f"context nests deeper than {MAX_DEPTH} levels, see spec §12.3",
        )
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return _encode_string(value)
    if isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise HostErrorException(
                HostError.CONTEXT_INVALID,
                f"{path}: integer exceeds 2^53; string-encode 64-bit identifiers, see spec §4.4",
            )
        return _format_number(float(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HostErrorException(
                HostError.CONTEXT_INVALID,
                f"{path}: NaN/Infinity is not JSON, see spec §4.4",
            )
        return _format_number(value)
    if isinstance(value, (list, tuple)):
        return (
            "[" + ",".join(_encode(v, depth + 1, f"{path}[{i}]") for i, v in enumerate(value)) + "]"
        )
    if isinstance(value, dict):
        ascii_only = True
        # Validate/recurse in the dict's own (insertion) order first —
        # matching :func:`_check_i_json`'s traversal order, so a payload
        # with more than one violation still names the same offending
        # path it always has — then sort the already-encoded ``(key,
        # value)`` pairs for the JCS-ordered output. Sorting afterwards
        # costs the same as sorting ``value.items()`` upfront would.
        encoded: list[tuple[str, str]] = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise HostErrorException(
                    HostError.CONTEXT_INVALID,
                    f"{path}: object key {k!r} is not a string, see spec §4.4",
                )
            _validate_string(k)
            ascii_only = ascii_only and k.isascii()
            encoded.append((k, _encode(v, depth + 1, f"{path}.{k}")))
        # RFC 8785 §3.2.3 sorts keys by UTF-16 code unit. For BMP text
        # (every code point <= 0x7F certainly qualifies) Python's native
        # str order already matches that — encoding every key to
        # UTF-16-BE just to compare is only needed once a key holds a
        # supplementary-plane character (surrogate pairs sort lower than
        # some BMP code units despite their scalar value being higher).
        encoded.sort(key=None if ascii_only else (lambda kv: kv[0].encode("utf-16-be")))
        body = ",".join(f'"{k.translate(_TRANSLATE_ESCAPES)}":{v}' for k, v in encoded)
        return "{" + body + "}"
    raise TypeError(f"object of type {type(value).__name__!r} is not JSON serializable")


def canonical_json(value: Any) -> str:
    """Serialize ``value`` per §10.1: lexicographic (UTF-16 code unit)
    key order, no whitespace, ECMA-262 numbers, RFC 8259 minimal string
    escapes.

    Rejects an integer literal anywhere in ``value`` beyond ±(2**53 - 1)
    (§4.4, §10.2): silently coercing it to a double would rewrite its
    bytes (non-injective), which §4.4 forbids. ``_encode`` enforces the
    NaN/Infinity/magnitude/depth guards inline and raises ``TypeError``
    for any value it cannot represent, so no separate validation pass
    over ``value`` is needed before walking it directly.
    """
    return _encode(value)


def _invalid(path: str, want: str) -> HostErrorException:
    return HostErrorException(
        HostError.CONTEXT_INVALID, f"$.{path}: missing or not {want} (see spec §4)"
    )


def _interception_point_str(ctx: dict[str, Any]) -> str:
    """The context's ``interception_point``, or a fail-closed error when
    it is absent or outside the closed §3 set."""
    ip = ctx.get("interception_point")
    if isinstance(ip, str) and ip in _INTERCEPTION_POINTS:
        return ip
    if ip is not None:
        raise HostErrorException(
            HostError.CONTEXT_INVALID,
            "$.interception_point: not one of the eight closed values (see spec §3)",
        )
    raise HostErrorException(
        HostError.CONTEXT_INVALID, "$.interception_point: missing or not a string (see spec §4.1)"
    )


def validate_envelope(ctx: dict[str, Any]) -> None:
    """§4.1/§4.2 envelope validation (fail closed, value-free details).

    Checks the required core and the per-point conditional fields —
    presence and JSON type only; full schema validation is the CTK's
    job. Run at the top of every emission (§6.3) so an invalid context
    is denied ``host_error:context_invalid`` instead of dispatching and
    earning a real-looking record over a partial preimage.
    """
    if not is_supported_spec_version(ctx.get("spec")):
        raise _invalid("spec", "a supported wire string (agent-hooks/0.1 or agent-hooks/draft)")
    ip = _interception_point_str(ctx)
    if not isinstance(ctx.get("timestamp"), str):
        raise _invalid("timestamp", "a string")
    sequence = ctx.get("sequence")
    if not (isinstance(sequence, int) and not isinstance(sequence, bool) and sequence >= 0):
        raise _invalid("sequence", "an integer >= 0")
    agent = ctx.get("agent")
    if not isinstance(agent, dict):
        raise _invalid("agent", "an object")
    agent_id = agent.get("id")
    if not (isinstance(agent_id, str) and agent_id):
        raise _invalid("agent.id", "a non-empty string")
    framework = agent.get("framework")
    fw_ok = (
        isinstance(framework, str)
        and framework != ""
        and framework.isascii()
        and all(c.islower() or c.isdigit() or c in "_-" for c in framework)
    )
    if not fw_ok:
        raise _invalid("agent.framework", "a ^[a-z0-9_-]+$ string")
    session = ctx.get("session")
    session_id = session.get("id") if isinstance(session, dict) else None
    if not (isinstance(session_id, str) and session_id):
        raise _invalid("session.id", "a non-empty string")
    if "target" not in ctx:
        raise _invalid("target", "present")
    # Conditional (§4.2): presence of each per-point field and its
    # required subfields.
    for key, sub in _CONDITIONAL.get(ip, ()):
        if key not in ctx:
            raise _invalid(key, "present at this interception point")
        if sub is not None:
            value = ctx[key]
            if not isinstance(value, dict):
                raise _invalid(key, "an object")
            for k in sub:
                if k not in value:
                    raise HostErrorException(
                        HostError.CONTEXT_INVALID, f"$.{key}.{k}: missing (see spec §4.2)"
                    )


def _filter_obj(v: Any, keep: tuple[str, ...]) -> Any:
    if isinstance(v, dict):
        return {k: val for k, val in v.items() if k in keep}
    return v


def _project_preimage(ctx: dict[str, Any]) -> dict[str, Any]:
    """The closed required+conditional projection of ``ctx`` (§10.2).
    Rejects an absent or unknown ``interception_point`` — a preimage over
    a guessed point would produce a real-looking identity for a context
    the schema forbids."""
    ip = _interception_point_str(ctx)
    out: dict[str, Any] = {}
    for key, sub in (*_REQUIRED, *_CONDITIONAL.get(ip, ())):
        if key in ctx:
            out[key] = _filter_obj(ctx[key], sub) if sub is not None else ctx[key]
    return out


def _check_depth(
    v: Any,
    depth: int = 1,
    *,
    host_error: HostError = HostError.CONTEXT_INVALID,
    message: str | None = None,
) -> None:
    """Fail closed when ``v`` nests deeper than :data:`MAX_DEPTH` (§12.3).

    ``host_error``/``message`` let other §12.3 depth gates (e.g. the §5
    verdict wire gate) reuse this with their own error code and wording;
    the context-identity default is unchanged."""
    if depth > MAX_DEPTH:
        raise HostErrorException(
            host_error,
            message or f"context nests deeper than {MAX_DEPTH} levels, see spec §12.3",
        )
    if isinstance(v, dict):
        for item in v.values():
            _check_depth(item, depth + 1, host_error=host_error, message=message)
    elif isinstance(v, (list, tuple)):
        for item in v:
            _check_depth(item, depth + 1, host_error=host_error, message=message)


def _check_i_json(v: Any, path: str = "$") -> None:
    """§10.2 input domain, in-memory half: reject integral values outside
    ±(2**53 - 1), and non-finite floats, anywhere in the projection.

    Unlike the Rust core — whose JSON parser silently coerces an integer
    literal beyond u64/i64 range to ``f64``, requiring a separate raw-text
    prescan (``scan_raw_integer_domain``) to catch it before that
    coercion — Python's ``json`` module parses any integer-syntax literal
    to an arbitrary-precision ``int``, so a single magnitude check here,
    after parsing, is complete on its own.

    Likewise, Rust's JSON parser can never produce a ``Number`` holding
    NaN/Infinity in the first place (§4.4: neither is valid JSON text),
    so the Rust core needs no runtime check for it; a Python ``dict``
    can hold a ``float('nan')``/``float('inf')`` directly without ever
    crossing a text boundary, so this in-memory check rejects it here
    instead of deferring to ``dumps``'s ``allow_nan=False`` guard deep
    inside :func:`canonical_json` (which would otherwise leak a raw
    ``ValueError`` instead of a fail-closed ``HostErrorException``).
    """
    if isinstance(v, bool):
        return
    if isinstance(v, int) and abs(v) > MAX_SAFE_INTEGER:
        raise HostErrorException(
            HostError.CONTEXT_INVALID,
            f"{path}: integer exceeds 2^53; string-encode 64-bit identifiers, see spec §4.4",
        )
    if isinstance(v, float) and not math.isfinite(v):
        raise HostErrorException(
            HostError.CONTEXT_INVALID,
            f"{path}: NaN/Infinity is not JSON, see spec §4.4",
        )
    if isinstance(v, dict):
        for k, item in v.items():
            _check_i_json(item, f"{path}.{k}")
    elif isinstance(v, (list, tuple)):
        for i, item in enumerate(v):
            _check_i_json(item, f"{path}[{i}]")


def context_identity(ctx: dict[str, Any]) -> str:
    """``"sha256:" + hex(SHA-256(canonical_json(ctx_rc)))`` (§10.2).

    Fails closed (``host_error:context_invalid`` with remediation detail)
    on a non-I-JSON projection or a §4-invalid context — an identity
    computed over a context whose conditional fields are absent would be
    a real-looking hash of a schema-forbidden shape.
    """
    validate_envelope(ctx)
    preimage = _project_preimage(ctx)
    # A dedicated depth pass stays separate (rather than also folding
    # into ``_encode``'s per-node check below) so a payload that is both
    # too deep *and* I-JSON-invalid still reports the depth violation —
    # matching this function's original two-pass behavior, where the
    # depth walk ran to completion before the I-JSON walk ever started.
    _check_depth(preimage)
    canonical = canonical_json(preimage)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
