# Copyright (c) Microsoft. All rights reserved.

"""Optional hosted/cross-process interceptor response envelope (§5.5).

Pure-Python port of the Rust core's ``InterceptorResponse``
(``sdk/rust/core/src/response.rs``); operates on native Python values
directly rather than round-tripping through the Rust FFI's JSON-string
boundary.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

from agent_hooks import canonical as _canonical
from agent_hooks._types import HostError, HostErrorException, Verdict, require_spec_version

#: Maximum RFC 8785 canonical byte length of ``extensions`` (§5.5).
RESPONSE_METADATA_MAX_BYTES = 65_536


def _valid_namespace(value: str) -> bool:
    """Whether ``value`` is a valid ``extensions`` namespace key (§5.5):
    ``[a-z][a-z0-9_]*``."""
    if not value or not ("a" <= value[0] <= "z"):
        return False
    return all("a" <= c <= "z" or "0" <= c <= "9" or c == "_" for c in value[1:])


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` rejecting a repeated member at any nesting
    level, matching the Rust core's ``Checked`` deserializer: transport
    JSON is untrusted, and Python's own parser silently keeps the last
    occurrence instead of failing closed."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise HostErrorException(HostError.VERDICT_INVALID, "duplicate object member")
        out[key] = value
    return out


def _parse_checked(text: str) -> Any:
    """Parse ``text``, rejecting duplicate object members at every
    nesting level (the raw-transport half of §5.5's envelope gate)."""
    try:
        return json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except HostErrorException:
        raise
    except ValueError as e:
        raise HostErrorException(HostError.VERDICT_INVALID, f"invalid result JSON: {e}") from e


@dataclass(frozen=True, slots=True)
class InterceptorResponse:
    """A canonical Verdict plus optional opaque transport response data (§5.5)."""

    verdict: Verdict
    extensions: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, raw: Any, spec: str) -> InterceptorResponse:
        """Parse an already-decoded JSON value (duplicate-member
        rejection, when required on raw transport text, is
        :meth:`from_json`'s job, not this one's)."""
        _canonical._check_depth(
            raw,
            host_error=HostError.VERDICT_INVALID,
            message="result exceeds the JSON nesting limit (§12.3)",
        )
        if not isinstance(raw, dict):
            raise HostErrorException(
                HostError.VERDICT_INVALID, "interceptor response must be a JSON object (§5.5)"
            )
        if "verdict" not in raw:
            return cls(verdict=Verdict.from_wire(raw, spec), extensions={})

        if any(key not in ("verdict", "extensions") for key in raw):
            raise HostErrorException(
                HostError.VERDICT_INVALID,
                "interceptor response contains an unknown root member (§5.5)",
            )
        verdict = Verdict.from_wire(raw["verdict"], spec)

        extensions: dict[str, Any] | None = None
        if "extensions" in raw:
            value = raw["extensions"]
            if not isinstance(value, dict):
                raise HostErrorException(
                    HostError.VERDICT_INVALID,
                    "interceptor response extensions must be an object (§5.5)",
                )
            for namespace in value:
                if not _valid_namespace(namespace):
                    raise HostErrorException(
                        HostError.VERDICT_INVALID,
                        "interceptor response contains an invalid extension namespace (§5.5)",
                    )
            extensions = value

        if extensions is not None:
            try:
                _canonical._check_i_json(extensions, "$")
            except HostErrorException as e:
                raise HostErrorException(
                    HostError.VERDICT_INVALID,
                    "response metadata integer exceeds 2^53; encode it as a string (§4.4)",
                ) from e
            metadata_bytes = len(_canonical.canonical_json(extensions).encode())
            if metadata_bytes > RESPONSE_METADATA_MAX_BYTES:
                raise HostErrorException(
                    HostError.VERDICT_INVALID,
                    f"interceptor response metadata canonical size {metadata_bytes} exceeds "
                    f"{RESPONSE_METADATA_MAX_BYTES} bytes (§5.5)",
                )

        return cls(verdict=verdict, extensions=dict(extensions) if extensions else {})

    @classmethod
    def from_json(cls, text: str, spec: str) -> InterceptorResponse:
        """Reject duplicates during JSON parsing before :meth:`from_wire`
        checks depth, metadata I-JSON, Verdict semantics and size."""
        raw = _parse_checked(text)
        return cls.from_wire(raw, spec)

    @classmethod
    def parse(cls, value: str | dict[str, Any], spec: str) -> InterceptorResponse:
        """Parse a bare Verdict or response envelope under the
        specification version ``spec`` names (the context's wire
        string).

        Pass raw JSON text when duplicate-member detection is required.
        """
        require_spec_version(spec)
        if isinstance(value, str):
            return cls.from_json(value, spec)
        return cls.from_wire(value, spec)

    def to_envelope_value(self) -> dict[str, Any]:
        """Always serialize the normalized envelope shape."""
        out: dict[str, Any] = {"verdict": self.verdict.to_wire()}
        if self.extensions:
            out["extensions"] = copy.deepcopy(self.extensions)
        return out

    def to_wire(self) -> dict[str, Any]:
        """Emit bare Verdict when no transport metadata is present."""

        if not self.extensions:
            return self.verdict.to_wire()
        return self.to_envelope_value()
