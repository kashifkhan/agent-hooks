# Copyright (c) Microsoft. All rights reserved.

"""Host declaration document (§7.7): loader, host registry and the
resolved form.

A declaration is one JSON object that fixes a host's configuration
(§7.1, §8, §10.1, §13.1), its declared surface (§13.1) and its
interceptor bindings. It is a versioned contract of its own
(``agent-hooks-declaration/<major>.<minor>``, §7.7.2), separate from
the wire version the document names in its required ``spec`` member
(:data:`~agent_hooks.SPEC_VERSION_0_1` or
:data:`~agent_hooks.SPEC_VERSION_DRAFT`) and from the package version.

Loading is a pipeline (§7.7.6). Step 1 (read the file) and step 11 (run
the host's kind resolvers) are this wrapper's; steps 2 to 10 run in the
Rust core behind one call (``_core.declaration_resolve``) against the
host's surface and the names its :class:`HostRegistry` holds, so a
document yields the same refusal class here as in every other SDK.
Refusals are construction errors (:class:`DeclarationError`), never
verdicts: no emitter exists yet, so there is no record to carry a §11
reason.

The entry points are on :class:`~agent_hooks.InterceptionEmitter`:
``from_declaration_path``, ``from_declaration_json``,
``from_declaration_value`` and ``from_declaration`` (a
:class:`HostDeclaration`, usually from :class:`DeclarationBuilder`).
"""

from __future__ import annotations

import contextlib
import copy
import errno
import json
import os
import re
import stat
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Final

from agent_hooks import canonical
from agent_hooks._types import (
    DECLARATION_VERSION,
    JCS_SHA256,
    SPEC_VERSION_DRAFT,
    SUPPORTED_DECLARATION_VERSIONS,
    ControlFailureNotice,
    EnforcementMode,
    InterceptionPoint,
    OnError,
    is_supported_spec_version,
    require_spec_version,
)
from agent_hooks.approval import ApprovalResolver
from agent_hooks.composition import (
    CompositionConfig,
    CompositionProfile,
    OnApproval,
    SynthesisPolicy,
)
from agent_hooks.context import AgentContext
from agent_hooks.interceptor import Interceptor, ManagedInterceptor

# ---- fixed bounds (§7.7.3) ---------------------------------------------------

#: Largest document the text paths accept, in bytes.
MAX_DOCUMENT_BYTES: Final[int] = 1 << 20
#: Deepest nesting a document may have; the core's ``MAX_DEPTH``.
MAX_DEPTH: Final[int] = 32
#: Longest binding ``id``, reference name and document ``id``.
MAX_ID_LEN: Final[int] = 64
#: Longest binding ``kind``.
MAX_KIND_LEN: Final[int] = 128
#: Longest ``exposure_bound`` and longest refusal detail.
MAX_DETAIL_LEN: Final[int] = 512
#: Most bindings one document may carry.
MAX_BINDINGS: Final[int] = 256
#: Largest timeout, in milliseconds (one hour).
MAX_TIMEOUT_MS: Final[int] = 3_600_000
#: Largest ``records.max_buffered``: 2^53 - 1 (§4.4's I-JSON bound), so
#: every accepted declaration stays canonicalisable.
MAX_BUFFERED_RECORDS: Final[int] = 9_007_199_254_740_991

#: The §3.2 lifecycle floor: the smallest declared surface.
FLOOR_POINTS: Final[frozenset[InterceptionPoint]] = frozenset(
    {
        InterceptionPoint.AGENT_STARTUP,
        InterceptionPoint.INPUT,
        InterceptionPoint.OUTPUT,
        InterceptionPoint.AGENT_SHUTDOWN,
    }
)

#: The closed capability vocabulary a surface may name (§13.1,
#: the versioned conformance vector schema). ``buffered_output`` is a value,
#: not a presence, and travels as the boolean surface member instead.
CAPABILITIES: Final[tuple[str, ...]] = (
    "model_calls",
    "tool_calls",
    "parallel_tool_calls",
    "streaming",
    "multi_turn",
    "int64_json",
    "bigint_json",
    "incremental_output",
    "host_declaration",
)

#: Whether this SDK bounds interceptor and resolver execution (§7).
#: The Python emitter always does (``asyncio.wait_for``), so a numeric
#: timeout in a declaration is always honoured.
INTERCEPTOR_TIMEOUT_SUPPORT: Final[str] = "bounded"

#: The contract versions each specification version defines (§7.7.2), by
#: wire string: 0.1 defines 1.0; the draft defines 1.0 and 1.1. A test pins
#: it to the core's ``declaration_versions().by_spec``.
DECLARATION_VERSIONS_BY_SPEC: Final[dict[str, tuple[str, tuple[str, ...]]]] = {
    "agent-hooks/0.1": ("agent-hooks-declaration/1.0", ("agent-hooks-declaration/1.0",)),
    "agent-hooks/draft": (DECLARATION_VERSION, SUPPORTED_DECLARATION_VERSIONS),
}


def current_declaration_version(spec: str) -> str:
    """The newest declaration contract version the specification version
    ``spec`` (a wire string) defines: what :class:`DeclarationBuilder`
    writes when the document says nothing else."""
    return DECLARATION_VERSIONS_BY_SPEC[require_spec_version(spec)][0]


def accepted_declaration_versions(spec: str) -> tuple[str, ...]:
    """The contract versions a document written for ``spec`` may carry."""
    return DECLARATION_VERSIONS_BY_SPEC[require_spec_version(spec)][1]


_RESERVED_KIND_SEGMENTS: Final[frozenset[str]] = frozenset({"agent_hooks", "ctk"})
_REFERENCE_RE = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_KIND_SEGMENT_RE = re.compile(r"[a-z][a-z0-9_-]*")
_PROVIDER_RE = re.compile(r"[a-z][a-z0-9_-]*")

#: Knobs each profile consults (§7.2), in the record's member order.
_CONSULTED_KNOBS: Final[dict[CompositionProfile, tuple[str, ...]]] = {
    CompositionProfile.SEQUENTIAL_FIRST_DENY: ("on_approval",),
    CompositionProfile.SEQUENTIAL_RUN_ALL: (),
    CompositionProfile.PARALLEL_STRICTEST: ("on_transform_conflict",),
    CompositionProfile.PARALLEL_UNANIMOUS: ("on_disagreement",),
}
_KNOB_VALUES: Final[dict[str, tuple[str, ...]]] = {
    "on_approval": ("stop", "resume"),
    "on_disagreement": ("deny", "approval"),
    "on_transform_conflict": ("deny", "approval"),
}
#: The contract version that introduced the ``on_error`` members
#: (``configuration.failure`` and ``bindings[].on_error``). A document
#: that declares an older version and carries them is refused as
#: ``unknown_field``.
_ON_ERROR_SINCE: Final[tuple[int, int]] = (1, 1)
#: The closed ``on_error`` set (§6.3).
_ON_ERROR_VALUES: Final[tuple[str, ...]] = ("deny", "continue")

# ---- step 5: closed levels (§7.7.6) -------------------------------------------

_ROOT_KEYS: Final[tuple[str, ...]] = (
    "$schema",
    "declaration",
    "spec",
    "id",
    "host",
    "configuration",
    "surface",
    "bindings",
    "extensions",
)
_HOST_KEYS: Final[tuple[str, ...]] = ("name", "version")
_CONFIGURATION_KEYS: Final[tuple[str, ...]] = (
    "mode",
    "composition",
    "identity_provider",
    "approval",
    "posture",
    "failure",
    "timeouts",
    "records",
)
_COMPOSITION_KEYS: Final[tuple[str, ...]] = (
    "profile",
    "on_approval",
    "on_disagreement",
    "on_transform_conflict",
)
_APPROVAL_KEYS: Final[tuple[str, ...]] = ("resolver", "redactor")
_POSTURE_KEYS: Final[tuple[str, ...]] = ("tool_seam_host_error",)
#: ``configuration.failure`` (§6.3, §7.7.3), introduced in 1.1.
_FAILURE_KEYS: Final[tuple[str, ...]] = ("on_error",)
_TIMEOUT_KEYS: Final[tuple[str, ...]] = ("interceptor_ms", "approval_resolver_ms")
_RECORD_KEYS: Final[tuple[str, ...]] = ("max_buffered",)
_SURFACE_KEYS: Final[tuple[str, ...]] = (
    "interception_points",
    "capabilities",
    "profiles",
    "buffered_output",
    "exposure_bound",
    "declaration_versions",
)
_BINDING_KEYS: Final[tuple[str, ...]] = ("id", "kind", "config", "at", "timeout_ms", "on_error")

#: Detail for an integer token outside the I-JSON safe range. It names
#: the constraint and never the value: the token may sit in ``config``.
_INTEGER_DOMAIN_DETAIL: Final[str] = (
    "integer exceeds 2^53 - 1 and has no RFC 8785 canonical form; "
    "string-encode 64-bit values, see spec §4.4"
)

_KNOB_DEFAULTS: Final[dict[str, str]] = {
    "on_approval": "stop",
    "on_disagreement": "deny",
    "on_transform_conflict": "deny",
}

_LIFECYCLE: Final[tuple[InterceptionPoint, ...]] = tuple(InterceptionPoint)


def _compact(value: Any) -> str:
    """Compact RFC 8259 JSON, the serialization the value path measures
    the 1 MiB bound against (§7.7.3). ``ensure_ascii=False`` so the text
    is UTF-8 sized like the JSON and file paths and like the core's own
    serializer, never ``\\uXXXX`` escapes six bytes wide; ``allow_nan=False``
    so a non-finite number is refused, never written as a bare literal."""
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _utf8_text(text: str) -> None:
    """Refuse text with no UTF-8 form (a lone surrogate) as ``malformed``
    before it reaches the core, which takes strict UTF-8; otherwise the
    conversion would raise ``UnicodeEncodeError``, not a refusal."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise _single(DeclarationErrorClass.MALFORMED, "", "document is not valid UTF-8") from None


def _too_deep(pointer: str) -> DeclarationError:
    return _single(DeclarationErrorClass.MALFORMED, pointer, f"nesting deeper than {MAX_DEPTH}")


def _check_value_shape(value: Any, pointer: str = "", depth: int = 0) -> None:
    """Refuse a value the wire cannot carry before it is serialized: an
    object key that is not a string (``json.dumps`` would coerce it to
    text, so the value path would accept a document no JSON text can
    carry), a string with no UTF-8 form (a lone surrogate, carried either
    directly or as a ``\\uXXXX`` escape the JSON parser accepted but
    strict UTF-8 cannot; the core's parser refuses this at parse time, so
    it must not reach later checks as if it were an ordinary string), and
    nesting deeper than :data:`MAX_DEPTH` (the text path refuses it in
    the core; here the walk stops at the bound, so neither it nor
    ``json.dumps`` recurses past it). Raises ``malformed`` naming the
    pointer of the offending container or string."""
    if isinstance(value, dict):
        if depth + 1 > MAX_DEPTH:
            raise _too_deep(pointer)
        for k, v in value.items():
            if not isinstance(k, str):
                raise _single(
                    DeclarationErrorClass.MALFORMED,
                    pointer,
                    "cannot serialize: object key is not a string",
                )
            _check_utf8_string(k, pointer)
            _check_value_shape(v, f"{pointer}/{_escape_pointer(k)}", depth + 1)
    elif isinstance(value, (list, tuple)):
        if depth + 1 > MAX_DEPTH:
            raise _too_deep(pointer)
        for i, v in enumerate(value):
            _check_value_shape(v, f"{pointer}/{i}", depth + 1)
    elif isinstance(value, str):
        _check_utf8_string(value, pointer)


def _check_utf8_string(value: str, pointer: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _single(
            DeclarationErrorClass.MALFORMED, pointer, "document is not valid UTF-8"
        ) from None


def _escape_pointer(token: str) -> str:
    """RFC 6901 token escaping."""
    return token.replace("~", "~0").replace("/", "~1")


def _ptr(parent: str, key: str) -> str:
    """``parent`` with one more RFC 6901 segment appended."""
    return f"{parent}/{_escape_pointer(key)}"


def _q(s: str) -> str:
    """Double-quoted, escaped, as the core prints names in findings."""
    return json.dumps(s)


def _truncate(s: str) -> str:
    """Bound a detail at :data:`MAX_DETAIL_LEN` characters, ellipsis
    included, as the core does."""
    if len(s) <= MAX_DETAIL_LEN:
        return s
    return s[: MAX_DETAIL_LEN - 1] + "…"


def _points_sorted(points: Iterable[InterceptionPoint]) -> list[str]:
    """Interception points in §3 lifecycle order, as wire strings."""
    chosen = set(points)
    return [p.value for p in _LIFECYCLE if p in chosen]


def _point(value: InterceptionPoint | str) -> InterceptionPoint:
    return value if isinstance(value, InterceptionPoint) else InterceptionPoint(value)


# ---- errors ------------------------------------------------------------------


class DeclarationErrorClass(StrEnum):
    """The eleven refusal classes (§7.7.6), in pipeline order. The value
    is the bare class name; :attr:`code` is the namespaced wire code."""

    UNREADABLE = "unreadable"
    MALFORMED = "malformed"
    VERSION_UNSUPPORTED = "version_unsupported"
    SPEC_UNSUPPORTED = "spec_unsupported"
    UNKNOWN_FIELD = "unknown_field"
    INVALID_FIELD = "invalid_field"
    INCONSISTENT = "inconsistent"
    SURFACE_UNSUPPORTED = "surface_unsupported"
    REFERENCE_UNRESOLVED = "reference_unresolved"
    KIND_UNKNOWN = "kind_unknown"
    BINDING_REJECTED = "binding_rejected"

    @property
    def code(self) -> str:
        """The namespaced code (``declaration_error:unknown_field``)."""
        return f"declaration_error:{self.value}"

    @classmethod
    def from_code(cls, code: str) -> DeclarationErrorClass:
        """Parse a namespaced code or a bare class name."""
        return cls(code.removeprefix("declaration_error:"))


@dataclass(frozen=True, slots=True)
class Finding:
    """One problem a load step found: a JSON pointer into the document
    (``/bindings/1/kind``; the empty string is the root) and a detail
    that names members, kinds and ids but never binding configuration."""

    pointer: str
    detail: str


class DeclarationError(ValueError):
    """A refused host declaration (§7.7.6).

    Carries one :attr:`error_class`, every :attr:`findings` entry that
    step produced and, for ``version_unsupported``, the
    :attr:`accepted` version set. :attr:`code` is the namespaced wire
    code (``declaration_error:<class>``). Raised before any emitter
    exists; it leaves no record.
    """

    def __init__(
        self,
        error_class: DeclarationErrorClass | str,
        findings: Sequence[Finding] | Finding,
        accepted: Sequence[str] = (),
    ) -> None:
        self.error_class = (
            error_class
            if isinstance(error_class, DeclarationErrorClass)
            else DeclarationErrorClass.from_code(error_class)
        )
        self.findings: tuple[Finding, ...] = (
            (findings,) if isinstance(findings, Finding) else tuple(findings)
        )
        self.accepted: tuple[str, ...] = tuple(accepted)
        parts = [self.code]
        for i, f in enumerate(self.findings):
            sep = ": " if i == 0 else "; "
            parts.append(f"{sep}{f.detail}" if f.pointer == "" else f"{sep}{f.pointer}: {f.detail}")
        super().__init__("".join(parts))

    @property
    def code(self) -> str:
        """``declaration_error:<class>``, the value that crosses the FFI."""
        return self.error_class.code


def _single(error_class: DeclarationErrorClass, pointer: str, detail: str) -> DeclarationError:
    return DeclarationError(error_class, Finding(pointer=pointer, detail=_truncate(detail)))


def _many(error_class: DeclarationErrorClass, findings: list[Finding]) -> DeclarationError:
    return DeclarationError(
        error_class, [Finding(pointer=f.pointer, detail=_truncate(f.detail)) for f in findings]
    )


def _version_error(detail: str, accepted: Sequence[str]) -> DeclarationError:
    """``version_unsupported`` at ``/declaration``, the detail appended
    with the accepted set (§7.7.2), as the core reports it."""
    return DeclarationError(
        DeclarationErrorClass.VERSION_UNSUPPORTED,
        Finding(
            pointer="/declaration",
            detail=_truncate(f"{detail}; accepted: {', '.join(accepted)}"),
        ),
        accepted,
    )


# ---- surface -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KnobSupport:
    """The knob values a host supports for one profile (§13.1 "profiles
    and knob values supported"). Only the knobs the profile consults
    are set; an empty set for a consulted knob is never valid."""

    on_approval: frozenset[str] = frozenset()
    on_disagreement: frozenset[str] = frozenset()
    on_transform_conflict: frozenset[str] = frozenset()

    @classmethod
    def full(cls, profile: CompositionProfile) -> KnobSupport:
        """Every value of every knob the profile consults."""
        return cls(**{knob: frozenset(_KNOB_VALUES[knob]) for knob in _CONSULTED_KNOBS[profile]})

    @classmethod
    def defaults_only(cls, profile: CompositionProfile) -> KnobSupport:
        """The §7.2 default value only, for every knob the profile consults."""
        return cls(
            **{knob: frozenset({_KNOB_DEFAULTS[knob]}) for knob in _CONSULTED_KNOBS[profile]}
        )

    def to_wire(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for knob in ("on_approval", "on_disagreement", "on_transform_conflict"):
            values: frozenset[str] = getattr(self, knob)
            if values:
                out[knob] = sorted(values)
        return out

    @classmethod
    def from_wire(cls, obj: Mapping[str, Any]) -> KnobSupport:
        return cls(**{k: frozenset(v) for k, v in obj.items()})

    def knob(self, name: str) -> frozenset[str]:
        """The value set for one knob by name (``""`` for an unknown
        or unconsulted name's absence of support)."""
        value: frozenset[str] = getattr(self, name, frozenset())
        return value

    def subset_of(self, other: KnobSupport) -> bool:
        """Whether every knob value this support names is also named
        by ``other``, per knob (§7.7.4 step 8)."""
        return all(
            self.knob(knob) <= other.knob(knob)
            for knob in ("on_approval", "on_disagreement", "on_transform_conflict")
        )


def _all_profiles_full() -> dict[CompositionProfile, KnobSupport]:
    return {p: KnobSupport.full(p) for p in CompositionProfile}


@dataclass(frozen=True, slots=True)
class HostSurface:
    """What the host's code can honour (§7.7.4, §13.1): the one value
    the loader checks a document against and the CTK derives the
    harness surface from. A document may select a subset of this, never
    more.

    Build it with :meth:`sdk_default` or :meth:`from_capabilities` and
    the ``with_*`` methods. Timeout support is not a member: this SDK
    always bounds execution (:data:`INTERCEPTOR_TIMEOUT_SUPPORT`).
    """

    #: Points the host emits. Always includes the §3.2 floor.
    interception_points: frozenset[InterceptionPoint] = FLOOR_POINTS
    #: Closed vocabulary (:data:`CAPABILITIES`).
    capabilities: frozenset[str] = frozenset({"host_declaration"})
    #: Profiles and the knob values supported under each.
    profiles: Mapping[CompositionProfile, KnobSupport] = field(default_factory=_all_profiles_full)
    #: The posture the code implements (§13.1): ``continue`` or ``terminate``.
    tool_seam_host_error: str = "continue"
    #: Whether the host may declare ``buffered_output: false`` (§12.1a).
    streams_unbuffered: bool = False
    #: The §12.1a exposure bound the host enforces. Required when
    #: ``capabilities`` names ``incremental_output``.
    exposure_bound: str | None = None
    #: Contract versions the host accepts; a subset of
    #: :data:`~agent_hooks.SUPPORTED_DECLARATION_VERSIONS`.
    declaration_versions: frozenset[str] = frozenset(SUPPORTED_DECLARATION_VERSIONS)

    @classmethod
    def sdk_default(cls) -> HostSurface:
        """The smallest honest surface for this SDK: the lifecycle
        floor, ``host_declaration``, every profile with every knob
        value, posture ``continue``, buffered output and every accepted
        contract version. A host adds what its runtime does."""
        return cls()

    @classmethod
    def from_capabilities(
        cls, capabilities: Iterable[str], tool_seam_host_error: str = "continue"
    ) -> HostSurface:
        """The surface the CTK derives from a harness's capability list
        and posture (§7.7.9): the floor plus the model points iff
        ``model_calls`` plus the tool points iff ``tool_calls``. A list
        naming ``incremental_output`` needs :meth:`with_exposure_bound`
        as well, or the core refuses the surface."""
        points = set(FLOOR_POINTS)
        caps: set[str] = set()
        unbuffered = False
        for c in capabilities:
            if c == "model_calls":
                points |= {InterceptionPoint.PRE_MODEL_CALL, InterceptionPoint.POST_MODEL_CALL}
            elif c == "tool_calls":
                points |= {InterceptionPoint.PRE_TOOL_CALL, InterceptionPoint.POST_TOOL_CALL}
            elif c == "incremental_output":
                unbuffered = True
            caps.add(c)
        return cls(
            interception_points=frozenset(points),
            capabilities=frozenset(caps),
            tool_seam_host_error=tool_seam_host_error,
            streams_unbuffered=unbuffered,
        )

    def with_points(self, points: Iterable[InterceptionPoint | str]) -> HostSurface:
        """Add the model points, the tool points, or both."""
        return replace(
            self, interception_points=self.interception_points | {_point(p) for p in points}
        )

    def with_capabilities(self, capabilities: Iterable[str]) -> HostSurface:
        """Add capabilities."""
        return replace(self, capabilities=self.capabilities | set(capabilities))

    def with_exposure_bound(self, bound: str) -> HostSurface:
        """State the §12.1a exposure bound an incremental host enforces.
        Also marks the host as able to declare ``buffered_output: false``."""
        return replace(self, exposure_bound=bound, streams_unbuffered=True)

    def to_wire(self) -> dict[str, Any]:
        """The JSON form the core's ``declaration_resolve`` receives."""
        out: dict[str, Any] = {
            "interception_points": _points_sorted(self.interception_points),
            "capabilities": sorted(self.capabilities),
            "profiles": {p.value: k.to_wire() for p, k in sorted(self.profiles.items())},
            "tool_seam_host_error": self.tool_seam_host_error,
            "streams_unbuffered": self.streams_unbuffered,
            "interceptor_timeout": INTERCEPTOR_TIMEOUT_SUPPORT,
            "declaration_versions": sorted(self.declaration_versions),
        }
        if self.exposure_bound is not None:
            out["exposure_bound"] = self.exposure_bound
        return out

    def validate(self) -> None:
        """Check this surface against the closed vocabularies, the §3.2
        floor and the omission pairs (§7.7.4, a direct port of the
        core's ``HostSurface::validate``). A surface that fails is a
        programming error of the host (``ValueError``), never a
        refusal of a document."""
        findings: list[Finding] = []
        for p in FLOOR_POINTS:
            if p not in self.interception_points:
                findings.append(
                    Finding(
                        pointer="/surface/interception_points",
                        detail=f"host surface lacks the §3.2 floor point {p.value}",
                    )
                )

        def has(p: InterceptionPoint) -> bool:
            return p in self.interception_points

        model_points = has(InterceptionPoint.PRE_MODEL_CALL) and has(
            InterceptionPoint.POST_MODEL_CALL
        )
        tool_points = has(InterceptionPoint.PRE_TOOL_CALL) and has(InterceptionPoint.POST_TOOL_CALL)
        if has(InterceptionPoint.PRE_MODEL_CALL) != has(InterceptionPoint.POST_MODEL_CALL):
            findings.append(
                Finding(
                    pointer="/surface/interception_points",
                    detail="host surface omits one model point; pre_model_call and "
                    "post_model_call are omitted together or not at all (see spec §3.2)",
                )
            )
        if has(InterceptionPoint.PRE_TOOL_CALL) != has(InterceptionPoint.POST_TOOL_CALL):
            findings.append(
                Finding(
                    pointer="/surface/interception_points",
                    detail="host surface omits one tool point; pre_tool_call and "
                    "post_tool_call are omitted together or not at all (see spec §3.2)",
                )
            )
        if ("model_calls" in self.capabilities) != model_points:
            findings.append(
                Finding(
                    pointer="/surface/capabilities",
                    detail="host surface lists model_calls iff it emits both model "
                    "points (see spec §3.2)",
                )
            )
        if ("tool_calls" in self.capabilities) != tool_points:
            findings.append(
                Finding(
                    pointer="/surface/capabilities",
                    detail="host surface lists tool_calls iff it emits both tool "
                    "points (see spec §3.2)",
                )
            )
        for c in sorted(self.capabilities):
            if c not in CAPABILITIES:
                findings.append(
                    Finding(
                        pointer="/surface/capabilities",
                        detail=f"host surface names an unknown capability {_q(c)}",
                    )
                )
        if "incremental_output" in self.capabilities:
            if not self.streams_unbuffered:
                findings.append(
                    Finding(
                        pointer="/surface/capabilities",
                        detail="host surface names incremental_output but cannot "
                        "declare buffered_output: false",
                    )
                )
            if not model_points:
                findings.append(
                    Finding(
                        pointer="/surface/capabilities",
                        detail="host surface names incremental_output without both "
                        "model points; it is mediated at post_model_call "
                        "(see spec §7.7.4)",
                    )
                )
            if self.exposure_bound is None:
                findings.append(
                    Finding(
                        pointer="/surface/exposure_bound",
                        detail="host surface names incremental_output without an "
                        "exposure bound (see spec §12.1a)",
                    )
                )
            elif not self.exposure_bound or len(self.exposure_bound) > MAX_DETAIL_LEN:
                findings.append(
                    Finding(
                        pointer="/surface/exposure_bound",
                        detail=f"host surface exposure bound must be 1 to {MAX_DETAIL_LEN} "
                        "characters",
                    )
                )
        for v in sorted(self.declaration_versions):
            if v not in SUPPORTED_DECLARATION_VERSIONS:
                findings.append(
                    Finding(
                        pointer="/surface/declaration_versions",
                        detail=f"host surface accepts {_q(v)}, which this SDK does not support",
                    )
                )
        for profile in CompositionProfile:
            if profile not in self.profiles:
                continue
            knobs = self.profiles[profile]
            for knob in _CONSULTED_KNOBS[profile]:
                if not knobs.knob(knob):
                    findings.append(
                        Finding(
                            pointer=_ptr("/surface/profiles", profile.value),
                            detail=f"host surface supports no value for consulted knob {knob}",
                        )
                    )
            if not knobs.subset_of(KnobSupport.full(profile)):
                findings.append(
                    Finding(
                        pointer=_ptr("/surface/profiles", profile.value),
                        detail="host surface names a knob the profile does not consult "
                        "or a value outside the closed set",
                    )
                )
        if findings:
            parts = [f.detail if f.pointer == "" else f"{f.pointer}: {f.detail}" for f in findings]
            raise ValueError("host surface is invalid: " + "; ".join(parts))


# ---- registry ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BindingContext:
    """What a kind resolver learns about the binding it builds (§7.7.5)."""

    id: str
    kind: str
    #: The resolved ``at`` set.
    at: frozenset[InterceptionPoint]
    #: The resolved per-binding bound in seconds; ``None`` is unbounded.
    timeout: float | None
    #: The document's ``host`` block, when present.
    host: Mapping[str, Any] | None
    #: The document's ``declaration`` value.
    declaration_version: str
    #: The resolved failure posture of the binding (§6.3.1, §7.7.5): its
    #: own ``on_error``, else ``configuration.failure.on_error``, else
    #: ``deny``.
    on_error: OnError = OnError.DENY


#: Host code that turns one binding's ``config`` into one interceptor,
#: or refuses it by raising (the message MUST NOT echo the config).
KindResolver = Callable[[Any, BindingContext], Interceptor]

#: Host code that turns one binding's ``config`` into one
#: :class:`~agent_hooks.ManagedInterceptor` (an interceptor that owns
#: its own deadline, §6.3.1), or refuses it by raising.
#: ``BindingContext.timeout`` is the bound the interceptor receives
#: again on every call.
ManagedKindResolver = Callable[[Any, BindingContext], ManagedInterceptor]


def valid_reference(name: str) -> bool:
    """Reference grammar for resolver and redactor names and binding
    ids: ``^[a-z][a-z0-9_-]{0,63}$``."""
    return _REFERENCE_RE.fullmatch(name) is not None


def valid_kind(kind: str) -> bool:
    """Binding kind grammar (§7.7.5): dot-separated lowercase segments,
    at least two, at most 128 characters."""
    segments = kind.split(".")
    return (
        len(kind) <= MAX_KIND_LEN
        and len(segments) >= 2
        and all(_KIND_SEGMENT_RE.fullmatch(s) for s in segments)
    )


# ---- resolution algorithm (§7.7.6 steps 2-10) ---------------------------------
#
# A pure-Python port of ``sdk/rust/core/src/declaration.rs``'s free
# functions, reached from the wrapper SDK the same way the Rust FFI's
# own ``declaration_resolve`` is: ``resolve_document`` runs steps 2 to
# 10 in one call, exactly as ``_core.declaration_resolve`` used to.
# ``check_principal_channel`` (the core's own ``HostRegistry``'s step 8
# control-failure-notifier check) has no port here: the FFI boundary
# every wrapper SDK uses has no notifier concept, so this SDK's
# equivalent check already runs at step 11 (``InterceptionEmitter``).


def _ascii_lower(c: str) -> bool:
    return "a" <= c <= "z"


def _ascii_digit(c: str) -> bool:
    return "0" <= c <= "9"


class _DuplicateKey(ValueError):
    """Raised by :func:`_no_duplicate_keys` from inside ``json.loads``;
    caught and translated to a ``malformed`` :class:`DeclarationError`."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(key)


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` rejecting a repeated member at any nesting
    level, matching the core's ``Checked`` deserializer."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


def _parse_document(text: str) -> Any:
    """Step 2: parse ``text`` under §7.7.6's bounds: at most
    :data:`MAX_DOCUMENT_BYTES`, no duplicate keys, nesting at most
    :data:`MAX_DEPTH`, nothing after the value (``json.loads`` already
    refuses trailing content on its own)."""
    size = len(text.encode("utf-8"))
    if size > MAX_DOCUMENT_BYTES:
        raise _single(
            DeclarationErrorClass.MALFORMED,
            "",
            f"document is {size} bytes; the bound is {MAX_DOCUMENT_BYTES}",
        )
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except _DuplicateKey as e:
        raise _single(
            DeclarationErrorClass.MALFORMED,
            "",
            f"not a valid JSON document: duplicate key {e.key!r}",
        ) from None
    except ValueError as e:
        raise _single(
            DeclarationErrorClass.MALFORMED, "", f"not a valid JSON document: {e}"
        ) from None
    try:
        _check_value_shape(value)
    except RecursionError:
        raise _too_deep("") from None
    return value


# ---- steps 3 and 4: versions ---------------------------------------------------


def _parse_declaration_version(s: str) -> tuple[int, int] | None:
    """Parse ``agent-hooks-declaration/<major>.<minor>``."""
    prefix = "agent-hooks-declaration/"
    if not s.startswith(prefix):
        return None
    rest = s[len(prefix) :]
    if "." not in rest:
        return None
    maj, _, minr = rest.partition(".")

    def ok(p: str) -> bool:
        return bool(p) and len(p) <= 9 and all(_ascii_digit(c) for c in p)

    if not ok(maj) or not ok(minr):
        return None
    return (int(maj), int(minr))


def _document_spec(doc: dict[str, Any]) -> str | None:
    """The document's ``spec`` member, when it names a supported
    version; ``None`` otherwise (step 4 then refuses it)."""
    s = doc.get("spec")
    return s if isinstance(s, str) and s in DECLARATION_VERSIONS_BY_SPEC else None


def _accepted_declaration_versions_for(doc: dict[str, Any]) -> tuple[str, ...]:
    spec = _document_spec(doc)
    if spec is None:
        return SUPPORTED_DECLARATION_VERSIONS
    return DECLARATION_VERSIONS_BY_SPEC[spec][1]


def _check_version(doc: dict[str, Any]) -> None:
    accepted = _accepted_declaration_versions_for(doc)
    if "declaration" not in doc:
        raise _version_error("declaration is missing", accepted)
    v = doc["declaration"]
    if not isinstance(v, str):
        raise _version_error("declaration is not a string", accepted)
    if v in accepted:
        return
    defined_by = ""
    for wire, (_, versions) in DECLARATION_VERSIONS_BY_SPEC.items():
        if v in versions:
            defined_by = f"; {wire} accepts it"
            break
    under = _document_spec(doc) or "the document's spec"
    raise _version_error(f"declaration {v!r} is not accepted under {under}{defined_by}", accepted)


def _check_spec(doc: dict[str, Any]) -> None:
    supported = ", ".join(DECLARATION_VERSIONS_BY_SPEC)

    def unsupported(detail: str) -> DeclarationError:
        return _single(DeclarationErrorClass.SPEC_UNSUPPORTED, "/spec", detail)

    if "spec" not in doc:
        raise unsupported(
            "spec is missing; a document names the specification version it is "
            f"written for ({supported})"
        )
    spec = doc["spec"]
    if not isinstance(spec, str):
        raise unsupported("spec is not a string")
    if spec not in DECLARATION_VERSIONS_BY_SPEC:
        raise unsupported(f"spec {spec!r} is not a version this loader supports ({supported})")


# ---- step 5: closed levels ------------------------------------------------------


def _unknown_in(
    obj: dict[str, Any], allowed: Sequence[str], pointer: str, out: list[Finding]
) -> None:
    for k in sorted(obj):
        if k not in allowed:
            out.append(Finding(pointer=_ptr(pointer, k), detail=f"unknown member {_q(k)}"))


def _object_at(parent: dict[str, Any] | None, key: str) -> dict[str, Any] | None:
    if parent is None:
        return None
    v = parent.get(key)
    return v if isinstance(v, dict) else None


def _introduced_later(doc: dict[str, Any], since: tuple[int, int]) -> str | None:
    v = doc.get("declaration")
    if not isinstance(v, str):
        return None
    parsed = _parse_declaration_version(v)
    if parsed is None or parsed >= since:
        return None
    return v


def _check_unknown_fields(doc: dict[str, Any]) -> None:
    f: list[Finding] = []
    _unknown_in(doc, _ROOT_KEYS, "", f)
    host = _object_at(doc, "host")
    if host is not None:
        _unknown_in(host, _HOST_KEYS, "/host", f)
    cfg = _object_at(doc, "configuration")
    if cfg is not None:
        _unknown_in(cfg, _CONFIGURATION_KEYS, "/configuration", f)
        c = _object_at(cfg, "composition")
        if c is not None:
            _unknown_in(c, _COMPOSITION_KEYS, "/configuration/composition", f)
        a = _object_at(cfg, "approval")
        if a is not None:
            _unknown_in(a, _APPROVAL_KEYS, "/configuration/approval", f)
        p = _object_at(cfg, "posture")
        if p is not None:
            _unknown_in(p, _POSTURE_KEYS, "/configuration/posture", f)
        fl = _object_at(cfg, "failure")
        if fl is not None:
            _unknown_in(fl, _FAILURE_KEYS, "/configuration/failure", f)
        if "failure" in cfg:
            v = _introduced_later(doc, _ON_ERROR_SINCE)
            if v is not None:
                f.append(
                    Finding(
                        pointer="/configuration/failure",
                        detail=f'unknown member "failure" in {v}; it was introduced in '
                        "agent-hooks-declaration/1.1",
                    )
                )
        t = _object_at(cfg, "timeouts")
        if t is not None:
            _unknown_in(t, _TIMEOUT_KEYS, "/configuration/timeouts", f)
        r = _object_at(cfg, "records")
        if r is not None:
            _unknown_in(r, _RECORD_KEYS, "/configuration/records", f)
    surface = _object_at(doc, "surface")
    if surface is not None:
        _unknown_in(surface, _SURFACE_KEYS, "/surface", f)
        profiles = _object_at(surface, "profiles")
        if profiles is not None:
            for name in sorted(profiles):
                p = _ptr("/surface/profiles", name)
                profile = _profile_from_wire(name)
                if profile is None:
                    f.append(Finding(pointer=p, detail=f"unknown profile {_q(name)}"))
                    continue
                knobs = profiles[name]
                if isinstance(knobs, dict):
                    _unknown_in(knobs, _CONSULTED_KNOBS[profile], p, f)
    bindings = doc.get("bindings")
    if isinstance(bindings, list):
        for i, b in enumerate(bindings):
            if isinstance(b, dict):
                bp = f"/bindings/{i}"
                _unknown_in(b, _BINDING_KEYS, bp, f)
                if "on_error" in b:
                    v = _introduced_later(doc, _ON_ERROR_SINCE)
                    if v is not None:
                        f.append(
                            Finding(
                                pointer=f"{bp}/on_error",
                                detail=f'unknown member "on_error" in {v}; it was introduced '
                                "in agent-hooks-declaration/1.1",
                            )
                        )
    if f:
        raise _many(DeclarationErrorClass.UNKNOWN_FIELD, f)


def _profile_from_wire(name: str) -> CompositionProfile | None:
    try:
        return CompositionProfile(name)
    except ValueError:
        return None


# ---- step 6: types, enums, patterns, ranges, integer domain --------------------


def _scan_integer_domain(value: Any, pointer: str = "") -> list[str]:
    """The pointer of every integer-valued number in ``value`` whose
    magnitude exceeds 2^53 - 1, in document order. A Python ``dict``
    parsed by ``json.loads`` already distinguishes an integer-syntax
    token from a float-syntax one by type, so no raw-text rescan
    (``scan_integer_tokens`` in the core) is needed: a float literal
    parses to ``float``, never ``int``, regardless of magnitude."""
    out: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            out.extend(_scan_integer_domain(v, _ptr(pointer, k)))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out.extend(_scan_integer_domain(v, f"{pointer}/{i}"))
    elif (
        isinstance(value, int)
        and not isinstance(value, bool)
        and abs(value) > canonical.MAX_SAFE_INTEGER
    ):
        out.append(pointer)
    return out


class _Fields:
    """Step 6's type/enum/pattern/range checker; a direct port of the
    core's ``Fields``. Every method takes the containing object and a
    member key rather than an already-fetched value, so an absent key
    and an explicit ``null`` are told apart the way the core's
    ``Option<&Value>`` does."""

    __slots__ = ("out",)

    def __init__(self) -> None:
        self.out: list[Finding] = []

    def bad(self, pointer: str, detail: str) -> None:
        self.out.append(Finding(pointer=pointer, detail=_truncate(detail)))

    def string(self, obj: dict[str, Any], key: str, pointer: str) -> str | None:
        if key not in obj:
            return None
        v = obj[key]
        if isinstance(v, str):
            return v
        self.bad(pointer, "must be a string")
        return None

    def object(self, obj: dict[str, Any], key: str, pointer: str) -> dict[str, Any] | None:
        if key not in obj:
            return None
        v = obj[key]
        if isinstance(v, dict):
            return v
        self.bad(pointer, "must be an object")
        return None

    def array(self, obj: dict[str, Any], key: str, pointer: str) -> list[Any] | None:
        if key not in obj:
            return None
        v = obj[key]
        if isinstance(v, list):
            return v
        self.bad(pointer, "must be an array")
        return None

    def enum_str(self, obj: dict[str, Any], key: str, pointer: str, allowed: Sequence[str]) -> None:
        s = self.string(obj, key, pointer)
        if s is not None and s not in allowed:
            self.bad(pointer, f"{s!r} is not one of {list(allowed)!r}")

    def int_or_null(self, obj: dict[str, Any], key: str, pointer: str, lo: int, hi: int) -> None:
        if key not in obj:
            return
        v = obj[key]
        if v is None:
            return
        if isinstance(v, bool) or not isinstance(v, int) or not (lo <= v <= hi):
            self.bad(pointer, f"must be an integer from {lo} to {hi}, or null")

    def string_set(
        self,
        obj: dict[str, Any],
        key: str,
        pointer: str,
        allowed: Sequence[str],
        minimum: int,
    ) -> set[str] | None:
        arr = self.array(obj, key, pointer)
        if arr is None:
            return None
        seen: set[str] = set()
        ok = True
        for i, item in enumerate(arr):
            p = f"{pointer}/{i}"
            if not isinstance(item, str):
                self.bad(p, "must be a string")
                ok = False
            elif allowed and item not in allowed:
                self.bad(p, f"{item!r} is not one of {list(allowed)!r}")
                ok = False
            elif item in seen:
                self.bad(p, f"{item!r} is listed twice; the member is a set")
                ok = False
            else:
                seen.add(item)
        if len(arr) < minimum:
            self.bad(pointer, f"must list at least {minimum} item(s)")
            ok = False
        return seen if ok else None


def _check_fields(doc: dict[str, Any]) -> None:
    f = _Fields()
    f.string(doc, "$schema", "/$schema")
    id_ = f.string(doc, "id", "/id")
    if id_ is not None:
        ok = (
            len(id_) <= MAX_ID_LEN
            and len(id_) > 0
            and (_ascii_lower(id_[0]) or _ascii_digit(id_[0]))
            and all(_ascii_lower(c) or _ascii_digit(c) or c in ".-_" for c in id_[1:])
        )
        if not ok:
            f.bad("/id", "must match ^[a-z0-9][a-z0-9._-]{0,63}$")
    host = f.object(doc, "host", "/host")
    if host is not None:
        name = f.string(host, "name", "/host/name")
        if name is None and "name" not in host:
            f.bad("/host/name", "required when host is present")
        elif name is not None:
            ok = (
                bool(name)
                and len(name) <= 64
                and all(_ascii_lower(c) or _ascii_digit(c) or c in "_-" for c in name)
            )
            if not ok:
                f.bad("/host/name", "must match ^[a-z0-9_-]{1,64}$")
        version = f.string(host, "version", "/host/version")
        if version is not None and (not version or len(version) > 64):
            f.bad("/host/version", "must be 1 to 64 characters")
    cfg = f.object(doc, "configuration", "/configuration")
    if cfg is not None:
        f.enum_str(cfg, "mode", "/configuration/mode", ("enforce", "evaluate_only"))
        c = f.object(cfg, "composition", "/configuration/composition")
        if c is not None:
            f.enum_str(
                c,
                "profile",
                "/configuration/composition/profile",
                tuple(p.value for p in CompositionProfile),
            )
            for knob in ("on_approval", "on_disagreement", "on_transform_conflict"):
                f.enum_str(c, knob, _ptr("/configuration/composition", knob), _KNOB_VALUES[knob])
        if "identity_provider" in cfg:
            v = cfg["identity_provider"]
            if v is None:
                pass
            elif isinstance(v, str):
                if v != JCS_SHA256 and (
                    len(v) > MAX_ID_LEN or not _PROVIDER_RE.fullmatch(v) or v.startswith("jcs")
                ):
                    f.bad(
                        "/configuration/identity_provider",
                        "custom provider names must match ^[a-z][a-z0-9_-]{0,63}$ and not "
                        "begin with jcs (see spec §10.1)",
                    )
            else:
                f.bad("/configuration/identity_provider", "must be a string or null")
        a = f.object(cfg, "approval", "/configuration/approval")
        if a is not None:
            for key in _APPROVAL_KEYS:
                p = _ptr("/configuration/approval", key)
                if key not in a:
                    continue
                v = a[key]
                if v is None:
                    continue
                if isinstance(v, str):
                    if not valid_reference(v):
                        f.bad(p, "must match ^[a-z][a-z0-9_-]{0,63}$")
                else:
                    f.bad(p, "must be a string or null")
        posture = f.object(cfg, "posture", "/configuration/posture")
        if posture is not None:
            f.enum_str(
                posture,
                "tool_seam_host_error",
                "/configuration/posture/tool_seam_host_error",
                ("continue", "terminate"),
            )
        fl = f.object(cfg, "failure", "/configuration/failure")
        if fl is not None:
            f.enum_str(fl, "on_error", "/configuration/failure/on_error", _ON_ERROR_VALUES)
        t = f.object(cfg, "timeouts", "/configuration/timeouts")
        if t is not None:
            for key in _TIMEOUT_KEYS:
                f.int_or_null(t, key, _ptr("/configuration/timeouts", key), 1, MAX_TIMEOUT_MS)
        r = f.object(cfg, "records", "/configuration/records")
        if r is not None:
            f.int_or_null(
                r, "max_buffered", "/configuration/records/max_buffered", 1, MAX_BUFFERED_RECORDS
            )
    surface = f.object(doc, "surface", "/surface")
    if surface is not None:
        point_names = tuple(p.value for p in _LIFECYCLE)
        points = f.string_set(
            surface, "interception_points", "/surface/interception_points", point_names, 4
        )
        if points is not None and len(points) > 8:
            f.bad("/surface/interception_points", "must list at most 8 points")
        f.string_set(surface, "capabilities", "/surface/capabilities", CAPABILITIES, 0)
        profiles = f.object(surface, "profiles", "/surface/profiles")
        if profiles is not None:
            # Step 5 already refused any name that is not a recognized
            # profile, so every key here is one by the time step 6 runs.
            for name in sorted(profiles):
                p = _ptr("/surface/profiles", name)
                profile = _profile_from_wire(name)
                obj = f.object(profiles, name, p)
                if profile is not None and obj is not None:
                    for knob in _CONSULTED_KNOBS[profile]:
                        if knob in obj:
                            f.string_set(obj, knob, _ptr(p, knob), _KNOB_VALUES[knob], 1)
        if "buffered_output" not in surface:
            buffered = True
        elif isinstance(surface["buffered_output"], bool):
            buffered = surface["buffered_output"]
        else:
            f.bad("/surface/buffered_output", "must be a boolean")
            buffered = True
        has_bound = "exposure_bound" in surface
        bound = f.string(surface, "exposure_bound", "/surface/exposure_bound")
        if bound is not None and (not bound or len(bound) > MAX_DETAIL_LEN):
            f.bad("/surface/exposure_bound", f"must be 1 to {MAX_DETAIL_LEN} characters")
        if has_bound and buffered:
            f.bad("/surface/exposure_bound", "permitted only when buffered_output is false")
        if not has_bound and not buffered:
            f.bad(
                "/surface/exposure_bound",
                "required when buffered_output is false (see spec §12.1a)",
            )
        arr = f.array(surface, "declaration_versions", "/surface/declaration_versions")
        if arr is not None:
            seen: set[str] = set()
            for i, v in enumerate(arr):
                p = f"/surface/declaration_versions/{i}"
                if isinstance(v, str) and _parse_declaration_version(v) is not None:
                    if v in seen:
                        f.bad(p, f"{v!r} is listed twice; the member is a set")
                    else:
                        seen.add(v)
                elif isinstance(v, str):
                    f.bad(p, "must match ^agent-hooks-declaration/[0-9]+\\.[0-9]+$")
                else:
                    f.bad(p, "must be a string")
            if not arr:
                f.bad("/surface/declaration_versions", "must list at least one version")
    point_names_all = tuple(p.value for p in _LIFECYCLE)
    if "bindings" not in doc:
        f.bad("/bindings", "required")
    else:
        bindings = doc["bindings"]
        if isinstance(bindings, list):
            if len(bindings) > MAX_BINDINGS:
                f.bad("/bindings", f"must list at most {MAX_BINDINGS} bindings")
            for i, b in enumerate(bindings):
                bp = f"/bindings/{i}"
                if not isinstance(b, dict):
                    f.bad(bp, "must be an object")
                    continue
                id_b = f.string(b, "id", _ptr(bp, "id"))
                if id_b is None and "id" not in b:
                    f.bad(_ptr(bp, "id"), "required")
                elif id_b is not None and not valid_reference(id_b):
                    f.bad(_ptr(bp, "id"), "must match ^[a-z][a-z0-9_-]{0,63}$")
                kind = f.string(b, "kind", _ptr(bp, "kind"))
                if kind is None and "kind" not in b:
                    f.bad(_ptr(bp, "kind"), "required")
                elif kind is not None and not valid_kind(kind):
                    f.bad(
                        _ptr(bp, "kind"),
                        "must match ^[a-z][a-z0-9_-]*(\\.[a-z][a-z0-9_-]*)+$ with at most "
                        f"{MAX_KIND_LEN} characters",
                    )
                f.string_set(b, "at", _ptr(bp, "at"), point_names_all, 1)
                f.int_or_null(b, "timeout_ms", _ptr(bp, "timeout_ms"), 1, MAX_TIMEOUT_MS)
                f.enum_str(b, "on_error", _ptr(bp, "on_error"), _ON_ERROR_VALUES)
        else:
            f.bad("/bindings", "must be an array")
    ext = f.object(doc, "extensions", "/extensions")
    if ext is not None:
        for k in sorted(ext):
            ok = (
                bool(k)
                and _ascii_lower(k[0])
                and all(_ascii_lower(c) or _ascii_digit(c) or c == "_" for c in k[1:])
            )
            if not ok:
                f.bad(
                    _ptr("/extensions", k),
                    "extension keys must match ^[a-z][a-z0-9_]*$ (see spec §4.6)",
                )
    # The whole document, config values included: an integer token
    # outside ±(2^53 - 1) has no RFC 8785 form, so the resolved
    # declaration could not canonicalise (§7.7.7). A member the range
    # checks above already reported keeps its one finding.
    reported = {x.pointer for x in f.out}
    for pointer in _scan_integer_domain(doc):
        if pointer not in reported:
            f.bad(pointer, _INTEGER_DOMAIN_DETAIL)
    if f.out:
        raise _many(DeclarationErrorClass.INVALID_FIELD, f.out)


# ---- resolution and step 7 ------------------------------------------------------


def _get_str(m: dict[str, Any] | None, k: str) -> str | None:
    if m is None:
        return None
    v = m.get(k)
    return v if isinstance(v, str) else None


def _get_int_or_null(m: dict[str, Any] | None, k: str) -> tuple[bool, int | None]:
    """``(False, None)`` when absent; ``(True, value)`` when present
    (``value`` is ``None`` for an explicit ``null``). By the time this
    runs, step 6 has already confirmed the value is an in-range
    integer or ``null``."""
    if m is None or k not in m:
        return False, None
    return True, m[k]


def _str_set(m: dict[str, Any] | None, k: str) -> frozenset[str] | None:
    if m is None:
        return None
    v = m.get(k)
    if not isinstance(v, list):
        return None
    return frozenset(s for s in v if isinstance(s, str))


def _point_set(m: dict[str, Any] | None, k: str) -> frozenset[InterceptionPoint] | None:
    if m is None:
        return None
    v = m.get(k)
    if not isinstance(v, list):
        return None
    out: set[InterceptionPoint] = set()
    for s in v:
        if isinstance(s, str):
            with contextlib.suppress(ValueError):
                out.add(InterceptionPoint(s))
    return frozenset(out)


def _stated_composition(doc: dict[str, Any]) -> CompositionConfig:
    """The document's composition as stated (knobs not yet resolved)."""
    cfg = _object_at(doc, "configuration")
    c = _object_at(cfg, "composition")
    profile_name = _get_str(c, "profile")
    profile = _profile_from_wire(profile_name) if profile_name is not None else None
    profile = profile or CompositionProfile.SEQUENTIAL_FIRST_DENY
    on_approval = {"stop": OnApproval.STOP, "resume": OnApproval.RESUME}.get(
        _get_str(c, "on_approval") or ""
    )
    on_disagreement = {"deny": SynthesisPolicy.DENY, "approval": SynthesisPolicy.APPROVAL}.get(
        _get_str(c, "on_disagreement") or ""
    )
    on_transform_conflict = {
        "deny": SynthesisPolicy.DENY,
        "approval": SynthesisPolicy.APPROVAL,
    }.get(_get_str(c, "on_transform_conflict") or "")
    return CompositionConfig(
        profile=profile,
        on_approval=on_approval,
        on_disagreement=on_disagreement,
        on_transform_conflict=on_transform_conflict,
    )


def _stated_profiles(p: dict[str, Any]) -> dict[CompositionProfile, KnobSupport]:
    out: dict[CompositionProfile, KnobSupport] = {}
    for name, knobs in p.items():
        profile = _profile_from_wire(name)
        if profile is None:
            continue
        support = KnobSupport.defaults_only(profile)
        if isinstance(knobs, dict):
            updates: dict[str, frozenset[str]] = {}
            for knob in _CONSULTED_KNOBS[profile]:
                s = _str_set(knobs, knob)
                if s is not None:
                    updates[knob] = s
            if updates:
                support = replace(support, **updates)
        out[profile] = support
    return out


def _resolve_surface(doc: dict[str, Any], code: HostSurface | None) -> dict[str, Any] | None:
    """Fill the surface from the document and, for absent members, from
    the code surface (``code=None`` fills nothing, keeping stated
    members only, so step 7 "as stated" can call this too)."""
    stated = _object_at(doc, "surface")
    if code is None:
        return None
    if stated is None:
        # §7.7.4: the host's own surface verbatim, including its
        # streaming posture.
        incremental = "incremental_output" in code.capabilities
        return {
            "interception_points": frozenset(code.interception_points),
            "capabilities": frozenset(code.capabilities),
            "profiles": dict(code.profiles),
            "buffered_output": not incremental,
            "exposure_bound": code.exposure_bound if incremental else None,
            "declaration_versions": frozenset(code.declaration_versions),
        }
    profiles_obj = _object_at(stated, "profiles")
    profiles = _stated_profiles(profiles_obj) if profiles_obj is not None else dict(code.profiles)
    points = _point_set(stated, "interception_points")
    caps = _str_set(stated, "capabilities")
    versions = _str_set(stated, "declaration_versions")
    bo = stated.get("buffered_output")
    return {
        "interception_points": points
        if points is not None
        else frozenset(code.interception_points),
        "capabilities": caps if caps is not None else frozenset(code.capabilities),
        "profiles": profiles,
        "buffered_output": bo if isinstance(bo, bool) else True,
        "exposure_bound": _get_str(stated, "exposure_bound"),
        "declaration_versions": versions
        if versions is not None
        else frozenset(code.declaration_versions),
    }


def _check_consistency(doc: dict[str, Any], code: HostSurface | None) -> None:
    """Step 7. With ``code`` absent, only members the document states
    are checked; with ``code`` present, the filled surface is checked
    too."""
    f: list[Finding] = []
    stated_surface = _object_at(doc, "surface")

    def filled_note(pointer: str) -> str:
        if not pointer.startswith("/surface/"):
            return ""
        member = pointer[len("/surface/") :].split("/", 1)[0]
        if stated_surface is not None and member in stated_surface:
            return ""
        if member in ("buffered_output", "exposure_bound") and stated_surface is not None:
            return f" (the document does not state /surface/{member}; the default applies)"
        return (
            f" (the document does not state /surface/{member}; it was filled from the host surface)"
        )

    def bad(pointer: str, detail: str) -> None:
        f.append(Finding(pointer=pointer, detail=_truncate(detail + filled_note(pointer))))

    surface = _resolve_surface(doc, code)

    def stated_field(fn: Callable[[dict[str, Any]], Any]) -> Any:
        return fn(stated_surface) if stated_surface is not None else None

    points = (
        surface["interception_points"]
        if surface is not None
        else stated_field(lambda s: _point_set(s, "interception_points"))
    )
    caps = (
        surface["capabilities"]
        if surface is not None
        else stated_field(lambda s: _str_set(s, "capabilities"))
    )
    profiles: dict[CompositionProfile, KnobSupport] | None = None
    if stated_surface is not None:
        profiles_obj = _object_at(stated_surface, "profiles")
        if profiles_obj is not None:
            profiles = _stated_profiles(profiles_obj)
    versions = (
        surface["declaration_versions"]
        if surface is not None
        else stated_field(lambda s: _str_set(s, "declaration_versions"))
    )
    if surface is not None:
        buffered = surface["buffered_output"]
    else:
        bo = stated_field(lambda s: s.get("buffered_output"))
        buffered = bo if isinstance(bo, bool) else True

    if points is not None:
        for p in FLOOR_POINTS:
            if p not in points:
                bad(
                    "/surface/interception_points",
                    f"the §3.2 floor requires {p.value}; omit only the model or tool points",
                )

        def has(p: InterceptionPoint) -> bool:
            return p in points  # type: ignore[operator]

        if has(InterceptionPoint.PRE_MODEL_CALL) != has(InterceptionPoint.POST_MODEL_CALL):
            bad(
                "/surface/interception_points",
                "pre_model_call and post_model_call are omitted together or not at all "
                "(see spec §3.2)",
            )
        if has(InterceptionPoint.PRE_TOOL_CALL) != has(InterceptionPoint.POST_TOOL_CALL):
            bad(
                "/surface/interception_points",
                "pre_tool_call and post_tool_call are omitted together or not at all "
                "(see spec §3.2)",
            )
        if caps is not None:
            model_points = has(InterceptionPoint.PRE_MODEL_CALL) and has(
                InterceptionPoint.POST_MODEL_CALL
            )
            tool_points = has(InterceptionPoint.PRE_TOOL_CALL) and has(
                InterceptionPoint.POST_TOOL_CALL
            )
            if ("model_calls" in caps) != model_points:
                bad(
                    "/surface/capabilities",
                    "model_calls is listed iff both model points are listed (see spec §3.2)",
                )
            if ("tool_calls" in caps) != tool_points:
                bad(
                    "/surface/capabilities",
                    "tool_calls is listed iff both tool points are listed (see spec §3.2)",
                )
    if caps is not None:
        if "incremental_output" in caps and buffered:
            bad(
                "/surface/capabilities",
                "incremental_output requires buffered_output: false (see spec §12.1)",
            )
        states_model_calls_rule = _document_spec(doc) == SPEC_VERSION_DRAFT
        if states_model_calls_rule and "incremental_output" in caps and "model_calls" not in caps:
            pair_reported = points is not None and (
                InterceptionPoint.PRE_MODEL_CALL in points
                and InterceptionPoint.POST_MODEL_CALL in points
            )
            if not pair_reported:
                bad(
                    "/surface/capabilities",
                    "incremental_output requires model_calls: it is mediated at "
                    "post_model_call (see spec §7.7.4)",
                )

    stated = _stated_composition(doc)
    consulted = _CONSULTED_KNOBS[stated.profile]

    def knob_present(k: str) -> bool:
        cfg = _object_at(doc, "configuration")
        c = _object_at(cfg, "composition")
        return c is not None and k in c

    for knob in ("on_approval", "on_disagreement", "on_transform_conflict"):
        if knob_present(knob) and knob not in consulted:
            bad(
                _ptr("/configuration/composition", knob),
                f"{stated.profile.value} does not consult {knob}; the member is refused, "
                "not cleared",
            )
    resolved_comp = stated.with_knob_defaults()
    if profiles is not None:
        support = profiles.get(resolved_comp.profile)
        if support is None:
            bad(
                "/configuration/composition/profile",
                f"{resolved_comp.profile.value} is not in surface.profiles",
            )
        else:
            values: list[tuple[str, str | None]] = [
                (
                    "on_approval",
                    resolved_comp.on_approval.value if resolved_comp.on_approval else None,
                ),
                (
                    "on_disagreement",
                    resolved_comp.on_disagreement.value if resolved_comp.on_disagreement else None,
                ),
                (
                    "on_transform_conflict",
                    resolved_comp.on_transform_conflict.value
                    if resolved_comp.on_transform_conflict
                    else None,
                ),
            ]
            for knob, value in values:
                if value is not None and value not in support.knob(knob):
                    bad(
                        _ptr("/configuration/composition", knob),
                        f"{value!r} is not in surface.profiles for {resolved_comp.profile.value}",
                    )

    own = doc.get("declaration")
    if versions is not None and isinstance(own, str) and own not in versions:
        bad("/surface/declaration_versions", f"must include the document's own declaration {own!r}")

    ids: set[str] = set()
    bindings_list = doc.get("bindings")
    if isinstance(bindings_list, list):
        for i, b in enumerate(bindings_list):
            if not isinstance(b, dict):
                continue
            bid = b.get("id")
            if isinstance(bid, str):
                if bid in ids:
                    bad(f"/bindings/{i}/id", f"binding id {bid!r} is used twice")
                else:
                    ids.add(bid)
            at = _point_set(b, "at")
            if at is not None and points is not None:
                for p in _LIFECYCLE:
                    if p in at and p not in points:
                        bad(f"/bindings/{i}/at", f"{p.value} is not in surface.interception_points")

    if f:
        raise _many(DeclarationErrorClass.INCONSISTENT, f)


def _check_surface(resolved: dict[str, Any], code: HostSurface) -> None:
    """Step 8: the resolved surface and configuration against the code."""
    f: list[Finding] = []

    def bad(pointer: str, detail: str) -> None:
        f.append(Finding(pointer=pointer, detail=_truncate(detail)))

    s = resolved["surface"]
    s_points = frozenset(InterceptionPoint(p) for p in s["interception_points"])
    for p in _LIFECYCLE:
        if p in s_points and p not in code.interception_points:
            bad("/surface/interception_points", f"the host does not emit {p.value}")
    s_caps = set(s["capabilities"])
    for c in sorted(s_caps - set(code.capabilities)):
        bad("/surface/capabilities", f"the host does not have capability {c!r}")
    for profile in CompositionProfile:
        if profile.value not in s["profiles"]:
            continue
        support = KnobSupport.from_wire(s["profiles"][profile.value])
        code_support = code.profiles.get(profile)
        if code_support is None:
            bad(_ptr("/surface/profiles", profile.value), "the host does not support this profile")
        elif not support.subset_of(code_support):
            bad(
                _ptr("/surface/profiles", profile.value),
                "the host does not support every listed knob value",
            )
    s_versions = set(s["declaration_versions"])
    for v in sorted(s_versions - set(code.declaration_versions)):
        bad("/surface/declaration_versions", f"the host does not accept {v!r}")
    composition = resolved["configuration"]["composition"]
    comp_profile = CompositionProfile(composition["profile"])
    code_support = code.profiles.get(comp_profile)
    if code_support is None:
        bad(
            "/configuration/composition/profile",
            f"the host does not support profile {comp_profile.value}",
        )
    else:
        for knob in ("on_approval", "on_disagreement", "on_transform_conflict"):
            value = composition.get(knob)
            if value is not None and value not in code_support.knob(knob):
                bad(
                    _ptr("/configuration/composition", knob),
                    f"the host does not support {knob} value {value!r} under {comp_profile.value}",
                )
    if not s["buffered_output"] and not code.streams_unbuffered:
        bad(
            "/surface/buffered_output",
            "the host buffers caller-bound output and cannot declare false",
        )
    posture = resolved["configuration"]["posture"]["tool_seam_host_error"]
    if posture != code.tool_seam_host_error:
        bad(
            "/configuration/posture/tool_seam_host_error",
            f"the host implements {code.tool_seam_host_error}, not {posture}",
        )
    # The core's unbounded-timeout branch has no port here:
    # INTERCEPTOR_TIMEOUT_SUPPORT is always "bounded" for this SDK
    # (asyncio.wait_for always bounds execution), so it can never fire.
    if f:
        raise _many(DeclarationErrorClass.SURFACE_UNSUPPORTED, f)


def _check_names(resolved: dict[str, Any], names: Mapping[str, Sequence[str]]) -> None:
    """Steps 9 and 10: named references, then binding kinds."""
    f: list[Finding] = []
    provider = resolved["configuration"]["identity_provider"]
    if (
        provider is not None
        and provider != JCS_SHA256
        and provider not in names["identity_providers"]
    ):
        f.append(
            Finding(
                pointer="/configuration/identity_provider",
                detail=f"no identity provider named {provider!r} is registered",
            )
        )
    resolver = resolved["configuration"]["approval"]["resolver"]
    if resolver is not None and resolver not in names["approval_resolvers"]:
        f.append(
            Finding(
                pointer="/configuration/approval/resolver",
                detail=f"no approval resolver named {resolver!r} is registered",
            )
        )
    redactor = resolved["configuration"]["approval"]["redactor"]
    if redactor is not None and redactor not in names["approval_redactors"]:
        f.append(
            Finding(
                pointer="/configuration/approval/redactor",
                detail=f"no approval redactor named {redactor!r} is registered",
            )
        )
    if f:
        raise _many(DeclarationErrorClass.REFERENCE_UNRESOLVED, f)
    for i, b in enumerate(resolved["bindings"]):
        if b["kind"] not in names["kinds"]:
            f.append(
                Finding(
                    pointer=f"/bindings/{i}/kind",
                    detail=f"no resolver is registered for kind {b['kind']!r} "
                    f"(binding {b['id']!r})",
                )
            )
    if f:
        raise _many(DeclarationErrorClass.KIND_UNKNOWN, f)


def _fill(doc: dict[str, Any], code: HostSurface) -> dict[str, Any]:
    """Build the resolved wire dict: every default filled, composition
    knobs resolved, ``$schema`` dropped, sets sorted (§7.7.3)."""
    cfg = _object_at(doc, "configuration")

    def sub(k: str) -> dict[str, Any] | None:
        return _object_at(cfg, k)

    mode = (
        EnforcementMode.EVALUATE_ONLY
        if _get_str(cfg, "mode") == "evaluate_only"
        else EnforcementMode.ENFORCE
    )
    if cfg is not None and "identity_provider" in cfg:
        v = cfg["identity_provider"]
        identity_provider = v if isinstance(v, str) else None
    else:
        identity_provider = JCS_SHA256
    approval = sub("approval")
    timeouts = sub("timeouts")
    present, interceptor_ms = _get_int_or_null(timeouts, "interceptor_ms")
    if not present:
        interceptor_ms = 5000
    present, approval_resolver_ms = _get_int_or_null(timeouts, "approval_resolver_ms")
    if not present:
        approval_resolver_ms = interceptor_ms
    failure = sub("failure")
    on_error_default_str = _get_str(failure, "on_error")
    on_error_default = (
        OnError(on_error_default_str)
        if on_error_default_str in {m.value for m in OnError}
        else OnError.DENY
    )
    surface = _resolve_surface(doc, code)
    assert surface is not None
    records = sub("records")
    present, max_buffered = _get_int_or_null(records, "max_buffered")
    if not present:
        max_buffered = None

    bindings: list[dict[str, Any]] = []
    for b in doc.get("bindings") or []:
        if not isinstance(b, dict):
            continue
        at = _point_set(b, "at")
        at_final = at if at is not None else surface["interception_points"]
        present_t, timeout_ms = _get_int_or_null(b, "timeout_ms")
        if not present_t:
            timeout_ms = interceptor_ms
        on_error_str = _get_str(b, "on_error")
        on_error = (
            OnError(on_error_str)
            if on_error_str in {m.value for m in OnError}
            else on_error_default
        )
        bindings.append(
            {
                "id": _get_str(b, "id") or "",
                "kind": _get_str(b, "kind") or "",
                "config": b.get("config", {}),
                "at": _points_sorted(at_final),
                "timeout_ms": timeout_ms,
                "on_error": on_error.value,
            }
        )

    out: dict[str, Any] = {
        "declaration": _get_str(doc, "declaration") or "",
        "spec": _get_str(doc, "spec") or "",
    }
    id_ = doc.get("id")
    if isinstance(id_, str):
        out["id"] = id_
    host = _object_at(doc, "host")
    if host is not None:
        h: dict[str, Any] = {"name": _get_str(host, "name") or ""}
        v = _get_str(host, "version")
        if v is not None:
            h["version"] = v
        out["host"] = h
    out["configuration"] = {
        "mode": mode.value,
        "composition": _stated_composition(doc).with_knob_defaults().to_wire(),
        "identity_provider": identity_provider,
        "approval": {
            "resolver": _get_str(approval, "resolver"),
            "redactor": _get_str(approval, "redactor"),
        },
        "posture": {
            "tool_seam_host_error": "terminate"
            if _get_str(sub("posture"), "tool_seam_host_error") == "terminate"
            else "continue",
        },
        "failure": {"on_error": on_error_default.value},
        "timeouts": {
            "interceptor_ms": interceptor_ms,
            "approval_resolver_ms": approval_resolver_ms,
        },
        "records": {"max_buffered": max_buffered},
    }
    out["surface"] = {
        "interception_points": _points_sorted(surface["interception_points"]),
        "capabilities": sorted(surface["capabilities"]),
        "profiles": {p.value: k.to_wire() for p, k in surface["profiles"].items()},
        "buffered_output": surface["buffered_output"],
        "declaration_versions": sorted(surface["declaration_versions"]),
    }
    if surface["exposure_bound"] is not None:
        out["surface"]["exposure_bound"] = surface["exposure_bound"]
    out["bindings"] = bindings
    ext = _object_at(doc, "extensions")
    out["extensions"] = dict(ext) if ext is not None else {}
    return out


def _resolve_surface_only(doc: dict[str, Any], surface: HostSurface) -> dict[str, Any]:
    """Steps 7 (filled) and 8: resolve a validated declaration against
    the host's code surface without a registry. The CTK uses this on a
    harness's own document to learn the surface a run is assessed
    against (§7.7.9)."""
    surface.validate()
    # §7.7.2: the host may accept fewer versions than this SDK does (a
    # host still on 1.0 refuses a 1.1 document). That is the same
    # refusal as an SDK that does not know the version, with the
    # host's set as the accepted set.
    version = doc.get("declaration")
    if not isinstance(version, str) or version not in surface.declaration_versions:
        raise _version_error(
            f"declaration {version!r} is not accepted by this host",
            sorted(surface.declaration_versions),
        )
    _check_consistency(doc, surface)
    resolved = _fill(doc, surface)
    _check_surface(resolved, surface)
    return resolved


def resolve_document(
    text: str, surface: HostSurface, names: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    """Steps 2 to 10 of §7.7.6 in pure Python: a direct port of the
    core's ``resolve``, reached the same way the FFI's own
    ``declaration_resolve`` used to be. Raises :class:`DeclarationError`
    on refusal."""
    value = _parse_document(text)
    if not isinstance(value, dict):
        raise _single(DeclarationErrorClass.MALFORMED, "", "document root is not a JSON object")
    _check_version(value)
    _check_spec(value)
    _check_unknown_fields(value)
    _check_fields(value)
    _check_consistency(value, None)
    resolved = _resolve_surface_only(value, surface)
    _check_names(resolved, names)
    return resolved


class HostRegistry:
    """Everything a host registers in code for a declaration to
    reference (§7.7.5): the code surface, kind resolvers, custom
    identity providers, approval resolvers and approval redactors.

    Kinds under the reserved ``agent_hooks`` and ``ctk`` segments are
    refused; :meth:`for_conformance` opens ``ctk`` for the CTK runner.
    Registering a name twice, or under the wrong grammar, is a
    programming error (``ValueError``), not a refusal of any document.
    """

    __slots__ = (
        "_allow_reserved",
        "_approval_redactors",
        "_approval_resolvers",
        "_identity_providers",
        "_kinds",
        "_managed_kinds",
        "_notifier",
        "_surface",
    )

    def __init__(self, surface: HostSurface | None = None) -> None:
        self._surface = surface if surface is not None else HostSurface.sdk_default()
        self._surface.validate()
        self._allow_reserved = False
        self._kinds: dict[str, KindResolver] = {}
        self._managed_kinds: dict[str, ManagedKindResolver] = {}
        self._notifier: Callable[[ControlFailureNotice], None] | None = None
        self._identity_providers: dict[str, Callable[[AgentContext], str]] = {}
        self._approval_resolvers: dict[str, ApprovalResolver] = {}
        self._approval_redactors: dict[str, Callable[[AgentContext], AgentContext]] = {}

    @classmethod
    def for_conformance(cls, surface: HostSurface | None = None) -> HostRegistry:
        """The conformance kit's registry: as the constructor, but the
        ``ctk`` kind segment may be registered."""
        out = cls(surface)
        out._allow_reserved = True
        return out

    @property
    def surface(self) -> HostSurface:
        return self._surface

    def kind(self, kind: str, resolver: KindResolver) -> HostRegistry:
        """Register a kind resolver: ``resolver(config, BindingContext)``
        returns one interceptor or raises."""
        self._check_kind(kind)
        self._kinds[kind] = resolver
        return self

    def managed_kind(self, kind: str, resolver: ManagedKindResolver) -> HostRegistry:
        """Register a resolver for a kind whose interceptors own their
        own deadline (§6.3.1): ``resolver(config, BindingContext)``
        returns one :class:`~agent_hooks.ManagedInterceptor` or raises.
        The kind grammar, the reserved segments and the one-registration
        rule are the same as for :meth:`kind`; one kind name is either
        managed or not."""
        self._check_kind(kind)
        self._managed_kinds[kind] = resolver
        return self

    def _check_kind(self, kind: str) -> None:
        if not valid_kind(kind):
            raise ValueError(
                f"host registry: kind {_q(kind)} does not match the kind grammar (see spec §7.7.5)"
            )
        head = kind.split(".", 1)[0]
        if head in _RESERVED_KIND_SEGMENTS and not (self._allow_reserved and head == "ctk"):
            raise ValueError(
                f"host registry: kind {_q(kind)} uses the reserved segment {_q(head)} "
                "(see spec §7.7.5)"
            )
        if kind in self._kinds or kind in self._managed_kinds:
            raise ValueError(f"host registry: kind {_q(kind)} registered twice")

    def control_failure_notifier(
        self, notifier: Callable[[ControlFailureNotice], None]
    ) -> HostRegistry:
        """Register the channel through which the host tells the
        principal that a control failed and the action continued
        (§6.3.1): the user in an interactive session, else the agent
        through the host's own message channel. A document in which any
        binding resolves to ``on_error: continue`` is refused at
        construction (``binding_rejected``) unless the registry holds
        one, so silent continuation cannot be reached by leaving this
        out."""
        self._notifier = notifier
        return self

    def identity_provider(self, name: str, fn: Callable[[AgentContext], str]) -> HostRegistry:
        """Register a custom identity provider (§10.1 name rules apply)."""
        if not _PROVIDER_RE.fullmatch(name) or name.startswith("jcs"):
            raise ValueError(
                f"host registry: identity provider name {_q(name)} must match "
                "^[a-z][a-z0-9_-]*$ and must not begin with 'jcs' (§10.1)"
            )
        if len(name) > MAX_ID_LEN:
            raise ValueError(
                f"host registry: identity provider name {_q(name)} exceeds {MAX_ID_LEN} characters"
            )
        if name in self._identity_providers:
            raise ValueError(f"host registry: identity provider {_q(name)} registered twice")
        self._identity_providers[name] = fn
        return self

    def approval_resolver(self, name: str, resolver: ApprovalResolver) -> HostRegistry:
        """Register an approval resolver under a reference name."""
        self._check_reference(name, "approval resolver")
        if name in self._approval_resolvers:
            raise ValueError(f"host registry: approval resolver {_q(name)} registered twice")
        self._approval_resolvers[name] = resolver
        return self

    def approval_redactor(
        self, name: str, fn: Callable[[AgentContext], AgentContext]
    ) -> HostRegistry:
        """Register an approval redactor under a reference name."""
        self._check_reference(name, "approval redactor")
        if name in self._approval_redactors:
            raise ValueError(f"host registry: approval redactor {_q(name)} registered twice")
        self._approval_redactors[name] = fn
        return self

    @staticmethod
    def _check_reference(name: str, what: str) -> None:
        if not valid_reference(name):
            raise ValueError(
                f"host registry: {what} name {_q(name)} does not match ^[a-z][a-z0-9_-]{{0,63}}$"
            )

    def names(self) -> dict[str, list[str]]:
        """The registered names, derived from what was registered and
        never hand-written (§7.7.5). Steps 9 and 10 check against them."""
        return {
            "identity_providers": sorted(self._identity_providers),
            "approval_resolvers": sorted(self._approval_resolvers),
            "approval_redactors": sorted(self._approval_redactors),
            "kinds": sorted([*self._kinds, *self._managed_kinds]),
        }

    def resolve(self, declaration: HostDeclaration) -> ResolvedDeclaration:
        """Steps 2 to 10 of §7.7.6: validate the document and resolve it
        against this registry's surface and names. Raises
        :class:`DeclarationError` on refusal. Does not run the kind
        resolvers (step 11); :meth:`InterceptionEmitter.from_declaration`
        does, and builds the emitter."""
        resolved = resolve_document(declaration.text, self._surface, self.names())
        return ResolvedDeclaration(resolved)

    # Looked up again at construction time, so bookkeeping drift between
    # the names the core checked and what this registry holds fails
    # closed (§7.7.5).
    def _kind_resolver(self, kind: str) -> KindResolver | None:
        return self._kinds.get(kind)

    def _managed_kind_resolver(self, kind: str) -> ManagedKindResolver | None:
        return self._managed_kinds.get(kind)

    def _control_failure_notifier_ref(self) -> Callable[[ControlFailureNotice], None] | None:
        return self._notifier

    def _identity_fn(self, name: str) -> Callable[[AgentContext], str] | None:
        return self._identity_providers.get(name)

    def _approval_resolver_ref(self, name: str) -> ApprovalResolver | None:
        return self._approval_resolvers.get(name)

    def _redactor_fn(self, name: str) -> Callable[[AgentContext], AgentContext] | None:
        return self._approval_redactors.get(name)


# ---- document ------------------------------------------------------------------

_IO_CLASS: Final[dict[int, str]] = {
    errno.ENOENT: "NotFound",
    errno.EACCES: "PermissionDenied",
    errno.EPERM: "PermissionDenied",
    errno.EISDIR: "IsADirectory",
    errno.ENOTDIR: "NotADirectory",
    errno.ELOOP: "FilesystemLoop",
    errno.ENAMETOOLONG: "InvalidFilename",
}


def _io_class(e: OSError) -> str:
    """The OS error class, never file contents (§7.7.6)."""
    if e.errno in _IO_CLASS:
        return _IO_CLASS[e.errno]
    return errno.errorcode.get(e.errno or 0, type(e).__name__)


@dataclass(frozen=True, slots=True)
class HostDeclaration:
    """A host declaration document as read from a path, JSON text, a
    value or the builder, before the core has seen it.

    Step 1 (the file read, ``unreadable``) runs in :meth:`from_path`;
    the value path refuses what it cannot serialize (``malformed``).
    Steps 2 to 10 run in the core when the document is resolved against
    a :class:`HostRegistry` (:meth:`HostRegistry.resolve`,
    :meth:`InterceptionEmitter.from_declaration`), with one refusal
    class per document on every SDK.

    This class holds the text and does not validate it: :meth:`from_json`
    and :meth:`from_path` accept text the core will later refuse, and
    :meth:`as_value` on text that is not JSON raises
    :class:`json.JSONDecodeError`. The refusal class a document gets at
    ``from_declaration`` is the same as on the SDKs that validate
    eagerly.
    """

    #: The JSON text the core receives.
    text: str

    def __post_init__(self) -> None:
        _utf8_text(self.text)

    @classmethod
    def from_path(cls, path: str | os.PathLike[str]) -> HostDeclaration:
        """Step 1: open exactly ``path``, require a regular file of at
        most :data:`MAX_DOCUMENT_BYTES`, strict UTF-8 without a
        byte-order mark, read once."""

        def unreadable(detail: str) -> DeclarationError:
            return _single(DeclarationErrorClass.UNREADABLE, "", detail)

        # Open first, then inspect the open descriptor, so the file
        # checked is the file read. O_NONBLOCK keeps the open from
        # hanging on a FIFO, which the type check then refuses; it has
        # no effect on a regular file.
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(path, flags)
        except OSError as e:
            # Windows refuses to open a directory (PermissionDenied)
            # before the type check below can run; report it as the
            # core does on every platform. Nothing is read here, so
            # the stat cannot steer what is read.
            if os.path.isdir(path):
                raise unreadable("not a regular file") from None
            raise unreadable(f"cannot open: {_io_class(e)}") from None
        except ValueError:
            # A path with an embedded NUL; the core reports the same
            # input as unreadable.
            raise unreadable("cannot open: InvalidFilename") from None
        try:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode):
                raise unreadable("not a regular file")
            if meta.st_size > MAX_DOCUMENT_BYTES:
                raise unreadable(
                    f"document is {meta.st_size} bytes; the bound is {MAX_DOCUMENT_BYTES}"
                )
            f = os.fdopen(fd, "rb")
        except OSError as e:
            os.close(fd)
            raise unreadable(f"cannot read: {_io_class(e)}") from None
        except DeclarationError:
            os.close(fd)
            raise
        # A bounded read: a file that grows between the stat and the
        # read is still loaded only up to the bound plus one byte.
        try:
            with f:
                data = f.read(MAX_DOCUMENT_BYTES + 1)
        except OSError as e:
            raise unreadable(f"cannot read: {_io_class(e)}") from None
        if len(data) > MAX_DOCUMENT_BYTES:
            raise unreadable(f"document is {len(data)} bytes; the bound is {MAX_DOCUMENT_BYTES}")
        if data.startswith(b"\xef\xbb\xbf"):
            raise unreadable("document starts with a byte-order mark")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise unreadable("document is not valid UTF-8") from None
        return cls(text)

    @classmethod
    def from_json(cls, text: str) -> HostDeclaration:
        """The JSON text path (steps 2 to 10 run in the core at resolve)."""
        if not isinstance(text, str):
            raise TypeError(f"from_json takes the document text (got {type(text).__name__})")
        return cls(text)

    @classmethod
    def from_value(cls, value: Any) -> HostDeclaration:
        """The value path: ``value`` is serialized to compact JSON and
        handed to the text path, so size, depth and shape checks are the
        same core code on every path. A value the wire cannot carry (a
        non-finite number, a non-JSON type, an object key that is not a
        string, nesting deeper than :data:`MAX_DEPTH`) is ``malformed``."""
        _check_value_shape(value)
        try:
            text = _compact(value)
        except (TypeError, ValueError) as e:
            raise _single(DeclarationErrorClass.MALFORMED, "", f"cannot serialize: {e}") from None
        except RecursionError:
            raise _too_deep("") from None
        return cls(text)

    @staticmethod
    def builder(spec: str) -> DeclarationBuilder:
        """A builder for the code path (§7.7.7), for a document written for
        the specification version ``spec`` (a wire string)."""
        return DeclarationBuilder(spec)

    def as_value(self) -> Any:
        """The document parsed as a Python value (duplicate keys
        collapse here; the core refuses them on the text)."""
        return json.loads(self.text)


_UNSET: Any = object()


class DeclarationBuilder:
    """Builds a declaration document in code, one setter per member
    (§7.7.7). :meth:`build` hands the document to
    :meth:`HostDeclaration.from_value`, so the code path is validated by
    the same core function, with the same classes, as a file.

    The constructor takes the specification version the document is
    written for (a wire string, :data:`~agent_hooks.SPEC_VERSION_0_1` or
    :data:`~agent_hooks.SPEC_VERSION_DRAFT`) and starts with ``spec`` set
    to it, ``bindings`` empty and ``declaration`` filled at build time
    with :func:`current_declaration_version` unless :meth:`version` names
    one; :meth:`empty` starts with nothing, for harnesses that must
    express an incomplete document.
    """

    __slots__ = ("_defaults", "_doc")

    def __init__(self, spec: str) -> None:
        self._doc: dict[str, Any] = {
            "spec": require_spec_version(spec, "DeclarationBuilder spec"),
            "bindings": [],
        }
        self._defaults = True

    @classmethod
    def empty(cls) -> DeclarationBuilder:
        out = cls(SPEC_VERSION_DRAFT)
        out._doc = {}
        out._defaults = False
        return out

    def _finished(self) -> dict[str, Any]:
        """The document with the build-time default applied."""
        doc = copy.deepcopy(self._doc)
        spec = doc.get("spec")
        if self._defaults and "declaration" not in doc and is_supported_spec_version(spec):
            doc["declaration"] = current_declaration_version(spec)
        return doc

    def _configuration(self) -> dict[str, Any]:
        out: dict[str, Any] = self._doc.setdefault("configuration", {})
        return out

    def _configuration_sub(self, key: str) -> dict[str, Any]:
        out: dict[str, Any] = self._configuration().setdefault(key, {})
        return out

    def _surface(self) -> dict[str, Any]:
        out: dict[str, Any] = self._doc.setdefault("surface", {})
        return out

    def version(self, v: str) -> DeclarationBuilder:
        """``declaration`` (defaults to :data:`~agent_hooks.DECLARATION_VERSION`)."""
        self._doc["declaration"] = v
        return self

    def spec(self, v: str) -> DeclarationBuilder:
        self._doc["spec"] = v
        return self

    def id(self, v: str) -> DeclarationBuilder:
        self._doc["id"] = v
        return self

    def host(self, name: str, version: str | None = None) -> DeclarationBuilder:
        h: dict[str, Any] = {"name": name}
        if version is not None:
            h["version"] = version
        self._doc["host"] = h
        return self

    def mode(self, mode: EnforcementMode | str) -> DeclarationBuilder:
        self._configuration()["mode"] = mode.value if isinstance(mode, EnforcementMode) else mode
        return self

    def composition(self, c: CompositionConfig) -> DeclarationBuilder:
        """The composition as the host states it. A knob the profile does
        not consult is written out and refused by :meth:`build`, exactly
        as in a file."""
        self._configuration()["composition"] = c.to_wire()
        return self

    def identity_provider(self, name: str | None) -> DeclarationBuilder:
        """``"jcs-sha256"`` or a custom name; ``None`` is identity-unbound
        (written as ``null``)."""
        self._configuration()["identity_provider"] = name
        return self

    def approval_resolver(self, name: str | None) -> DeclarationBuilder:
        self._configuration_sub("approval")["resolver"] = name
        return self

    def approval_redactor(self, name: str | None) -> DeclarationBuilder:
        self._configuration_sub("approval")["redactor"] = name
        return self

    def tool_seam_host_error(self, posture: str) -> DeclarationBuilder:
        self._configuration_sub("posture")["tool_seam_host_error"] = posture
        return self

    def failure_on_error(self, on_error: OnError | str) -> DeclarationBuilder:
        """``configuration.failure.on_error``: the document default every
        binding without its own ``on_error`` inherits (§6.3.1). Needs
        ``agent-hooks-declaration/1.1``, the builder's default version.
        The value is written as given, so a wrong one is refused by
        :meth:`build` as ``invalid_field``, exactly as in a file."""
        self._configuration_sub("failure")["on_error"] = (
            on_error.value if isinstance(on_error, OnError) else on_error
        )
        return self

    def interceptor_timeout_ms(self, ms: int | None) -> DeclarationBuilder:
        """``None`` writes ``null`` (unbounded)."""
        self._configuration_sub("timeouts")["interceptor_ms"] = ms
        return self

    def approval_resolver_timeout_ms(self, ms: int | None) -> DeclarationBuilder:
        """``None`` writes ``null`` (unbounded)."""
        self._configuration_sub("timeouts")["approval_resolver_ms"] = ms
        return self

    def max_buffered_records(self, n: int | None) -> DeclarationBuilder:
        """``None`` writes ``null`` (unbounded)."""
        self._configuration_sub("records")["max_buffered"] = n
        return self

    def surface_points(self, points: Iterable[InterceptionPoint | str]) -> DeclarationBuilder:
        self._surface()["interception_points"] = _points_sorted(_point(p) for p in points)
        return self

    def surface_capabilities(self, capabilities: Iterable[str]) -> DeclarationBuilder:
        self._surface()["capabilities"] = sorted(set(capabilities))
        return self

    def surface_profile(
        self, profile: CompositionProfile | str, knobs: KnobSupport
    ) -> DeclarationBuilder:
        """Declare support for one profile and its knob values."""
        key = profile.value if isinstance(profile, CompositionProfile) else profile
        self._surface().setdefault("profiles", {})[key] = knobs.to_wire()
        return self

    def buffered_output(
        self, buffered: bool, exposure_bound: str | None = None
    ) -> DeclarationBuilder:
        """``buffered_output`` and, when ``False``, the required exposure bound."""
        s = self._surface()
        s["buffered_output"] = buffered
        if exposure_bound is not None:
            s["exposure_bound"] = exposure_bound
        else:
            s.pop("exposure_bound", None)
        return self

    def surface_declaration_versions(self, versions: Iterable[str]) -> DeclarationBuilder:
        self._surface()["declaration_versions"] = sorted(set(versions))
        return self

    def bind(
        self,
        id: str,
        kind: str,
        config: Any = _UNSET,
        *,
        at: Iterable[InterceptionPoint | str] | None = None,
        timeout_ms: int | None = _UNSET,
        on_error: OnError | str | None = None,
    ) -> DeclarationBuilder:
        """Append one binding. ``config`` is written verbatim (``None``
        writes ``null``) and left out takes the document default ``{}``;
        ``at=None`` binds at every surface point; ``timeout_ms`` left
        out inherits the configured interceptor timeout, ``None`` writes
        ``null`` (unbounded), an integer bounds; ``on_error`` left
        ``None`` inherits ``configuration.failure.on_error`` (§6.3.1),
        else the binding's own posture is written as given."""
        b: dict[str, Any] = {"id": id, "kind": kind}
        if config is not _UNSET:
            b["config"] = config
        if at is not None:
            b["at"] = _points_sorted(_point(p) for p in at)
        if timeout_ms is not _UNSET:
            b["timeout_ms"] = timeout_ms
        if on_error is not None:
            b["on_error"] = on_error.value if isinstance(on_error, OnError) else on_error
        self._doc.setdefault("bindings", []).append(b)
        return self

    def extension(self, key: str, value: Any) -> DeclarationBuilder:
        """One ``extensions`` entry, kept verbatim."""
        self._doc.setdefault("extensions", {})[key] = value
        return self

    def raw(self, key: str, value: Any) -> DeclarationBuilder:
        """Set a top-level member verbatim. For members this builder has
        no setter for; the result is validated like any other document
        (an unknown member is refused as ``unknown_field``)."""
        self._doc[key] = value
        return self

    def to_value(self) -> dict[str, Any]:
        """The document as built, before validation."""
        return self._finished()

    def build(self) -> HostDeclaration:
        """The document, through :meth:`HostDeclaration.from_value`."""
        return HostDeclaration.from_value(self._finished())


# ---- resolved form -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResolvedBinding:
    """One binding with ``at``, ``timeout_ms`` and ``on_error`` filled."""

    id: str
    kind: str
    config: Any
    at: frozenset[InterceptionPoint]
    timeout_ms: int | None
    #: The binding's own ``on_error``, else the document default, else
    #: ``deny`` (§6.3.1).
    on_error: OnError = OnError.DENY


@dataclass(frozen=True, slots=True)
class ResolvedDeclaration:
    """The resolved declaration (§7.7.3 "Resolved form") as the core
    returned it: every default filled, composition knobs resolved as
    §7.2 resolves them, ``$schema`` dropped, sets sorted. Its canonical
    JSON is the equivalence oracle for the construction paths (§7.7.7).
    """

    _wire: dict[str, Any]

    def to_wire(self) -> dict[str, Any]:
        return copy.deepcopy(self._wire)

    def canonical_json(self) -> str:
        """RFC 8785 canonical JSON of the resolved form."""
        return canonical.canonical_json(self._wire)

    @property
    def version(self) -> str:
        """The contract version the document carried."""
        return str(self._wire["declaration"])

    @property
    def declaration(self) -> str:
        return self.version

    @property
    def spec(self) -> str:
        return str(self._wire["spec"])

    @property
    def id(self) -> str | None:
        return self._wire.get("id")

    @property
    def host(self) -> Mapping[str, Any] | None:
        return self._wire.get("host")

    def _member(self, key: str) -> Mapping[str, Any]:
        out: Mapping[str, Any] = self._wire[key]
        return out

    @property
    def configuration(self) -> Mapping[str, Any]:
        return self._member("configuration")

    @property
    def surface(self) -> Mapping[str, Any]:
        return self._member("surface")

    @property
    def extensions(self) -> Mapping[str, Any]:
        return self._member("extensions")

    @property
    def mode(self) -> EnforcementMode:
        return EnforcementMode(self.configuration["mode"])

    @property
    def composition(self) -> CompositionConfig:
        """The composition ``finalize`` stamps; the §7.2 defaults are
        already filled in."""
        return CompositionConfig.from_wire(self.configuration["composition"])

    @property
    def identity_provider(self) -> str | None:
        """The declared identity provider name (``None`` is unbound)."""
        name: str | None = self.configuration["identity_provider"]
        return name

    @property
    def failure_on_error(self) -> OnError:
        """``configuration.failure.on_error`` with its default filled
        (§6.3.1): the posture every binding without its own inherits.
        A 1.0 document resolves to ``deny``."""
        return OnError(self.configuration["failure"]["on_error"])

    @property
    def bindings(self) -> tuple[ResolvedBinding, ...]:
        return tuple(
            ResolvedBinding(
                id=b["id"],
                kind=b["kind"],
                config=b["config"],
                at=frozenset(InterceptionPoint(p) for p in b["at"]),
                timeout_ms=b["timeout_ms"],
                on_error=OnError(b["on_error"]),
            )
            for b in self._wire["bindings"]
        )


def _ms_to_seconds(ms: int | None) -> float | None:
    return None if ms is None else ms / 1000.0


__all__ = [
    "CAPABILITIES",
    "FLOOR_POINTS",
    "INTERCEPTOR_TIMEOUT_SUPPORT",
    "MAX_DETAIL_LEN",
    "MAX_DOCUMENT_BYTES",
    "MAX_ID_LEN",
    "MAX_KIND_LEN",
    "BindingContext",
    "DeclarationBuilder",
    "DeclarationError",
    "DeclarationErrorClass",
    "Finding",
    "HostDeclaration",
    "HostRegistry",
    "HostSurface",
    "KindResolver",
    "KnobSupport",
    "ManagedKindResolver",
    "ResolvedBinding",
    "ResolvedDeclaration",
    "valid_kind",
    "valid_reference",
]
