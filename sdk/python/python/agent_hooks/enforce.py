# Copyright (c) Microsoft. All rights reserved.

"""Stateless enforcement primitives (§6, §7.4, §8, §10.3). Pure-Python
port of the Rust core's ``enforce.rs``.

Transform application happens **during** dispatch in sequential
profiles (each interceptor sees the prior transforms' effect, §7.4)
and once, on the winner, in parallel profiles (§7.5). The emitter loop
calls :func:`apply_transform_to_ctx` at those points (``enforce`` mode)
or :func:`validate_transform` (``evaluate_only``, §8), and
:func:`finalize` once at the end to compute identities and build the
:class:`~agent_hooks.InterceptionRecord`. Both primitives are pure;
everything that calls back into user code stays in the emitter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agent_hooks import canonical
from agent_hooks._types import (
    JCS_SHA256,
    Decision,
    EnforcementMode,
    HostError,
    HostErrorException,
    InterceptionPoint,
    InterceptionRecord,
    Verdict,
    Warning,
)
from agent_hooks.composition import CompositionConfig

if TYPE_CHECKING:
    from agent_hooks._types import Transform, VerdictSummary


def _interception_point_of(ctx: dict[str, Any]) -> InterceptionPoint:
    point = ctx.get("interception_point")
    if not isinstance(point, str):
        raise HostErrorException(HostError.CONTEXT_INVALID, "$.interception_point: missing")
    try:
        return InterceptionPoint(point)
    except ValueError:
        raise HostErrorException(
            HostError.CONTEXT_INVALID, f"$.interception_point: unknown value {point!r}"
        ) from None


def _write_back_target(ip: InterceptionPoint, ctx: dict[str, Any], transformed: Any) -> None:
    """Mirror the applied ``target`` into the conditional field it
    aliases at ``ip`` (§4.3)."""
    if ip is InterceptionPoint.INPUT:
        ctx["input"] = transformed
    elif ip is InterceptionPoint.PRE_MODEL_CALL:
        ctx["messages"] = transformed
    elif ip is InterceptionPoint.POST_MODEL_CALL:
        ctx["response"] = transformed
    elif ip is InterceptionPoint.PRE_TOOL_CALL:
        tool_call = ctx.get("tool_call")
        if isinstance(tool_call, dict):
            tool_call["args"] = transformed
    elif ip is InterceptionPoint.POST_TOOL_CALL:
        tool_result = ctx.get("tool_result")
        if isinstance(tool_result, dict):
            tool_result["value"] = transformed
    elif ip is InterceptionPoint.OUTPUT:
        ctx["output"] = transformed
    # AGENT_STARTUP / AGENT_SHUTDOWN: no conditional target field.


def apply_transform_to_ctx(ctx: dict[str, Any], transform: Transform) -> None:
    """Apply one ``transform`` to the context's ``target`` and mirror it
    into the conditional field it aliases (§4.3, §5.2), mutating ``ctx``
    in place. Fails closed on a forbidden point or unresolvable path;
    the caller synthesizes the ``host_error`` deny. In ``evaluate_only``
    mode callers use :func:`validate_transform` instead (§8: validated,
    not applied)."""
    from agent_hooks import path as _path

    ip = _interception_point_of(ctx)
    if not ip.transform_permitted:
        raise HostErrorException(HostError.TRANSFORM_TARGET_FORBIDDEN, transform.path)
    target = ctx.get("target")
    applied = _path.apply(target, transform.path, transform.value)
    ctx["target"] = applied
    _write_back_target(ip, ctx, applied)


def validate_transform(ctx: dict[str, Any], transform: Transform) -> None:
    """§8 ``evaluate_only``: validate a transform against the current
    target without applying it."""
    from agent_hooks import path as _path

    ip = _interception_point_of(ctx)
    if not ip.transform_permitted:
        raise HostErrorException(HostError.TRANSFORM_TARGET_FORBIDDEN, transform.path)
    target = ctx.get("target")
    _path.apply(target, transform.path, transform.value)


@dataclass(slots=True)
class FinalizeMeta:
    """Everything :func:`finalize` needs beyond the context and
    combined verdict (§10.3)."""

    #: Provider output computed **before** dispatch; ``None`` when the
    #: identity provider is ``None`` or rejected the context.
    input_identity: str | None = None
    #: The declared provider name (§10.1). When ``JCS_SHA256``,
    #: :func:`finalize` computes ``enforced_identity`` from the
    #: post-fold context itself; a custom provider's host passes
    #: ``enforced_identity`` explicitly.
    identity_provider: str | None = None
    #: Pre-computed post-composition identity for custom providers.
    #: Ignored when ``identity_provider == JCS_SHA256``.
    enforced_identity: str | None = None
    #: True when the raw-text scan (§10.2) rejected the context at a
    #: JSON funnel: the parsed ``ctx`` then holds already-coerced
    #: numbers, so the JCS arm MUST NOT compute an identity from it (it
    #: would hash the rounded bytes). The record keeps the declared
    #: provider name with ``None`` identities — the §10.3 rejection
    #: shape.
    jcs_input_rejected: bool = False
    #: True when no transform was applied to the context after
    #: ``input_identity`` was computed (allow paths, evaluate_only):
    #: the bytes are unchanged, so the JCS arm reuses
    #: ``input_identity`` instead of re-canonicalizing and re-hashing
    #: the full payload. Only set by emitters that track fold state.
    unchanged_since_input: bool = False
    decided_by: int | None = None
    composition: CompositionConfig = field(default_factory=CompositionConfig.default)
    #: Declaration contract version the emitter was built from (§7.7.8);
    #: ``None`` for an emitter configured in code. Never defaulted
    #: here: a record claims a contract only when one governed the
    #: host.
    declaration: str | None = None
    #: Per-interceptor summaries (multi-verdict profiles, §10.3).
    verdicts: tuple[VerdictSummary, ...] = ()
    #: Sequential profiles (§7.4).
    fold_truncated: bool | None = None
    #: Consultation outcome: ``"approval"`` / ``"rejection"`` / ``None``
    #: (§7.6, §10.3).
    resolved_by: str | None = None
    #: Interceptors registered at emission time (§10.3).
    interceptors_registered: int = 0


_MAX_MESSAGE_BYTES = 256


def _truncate_message(s: str) -> str:
    """Truncate to at most 256 UTF-8 bytes on a character boundary,
    appending ``…`` when truncated (§10.3 projection)."""
    encoded = s.encode("utf-8")
    if len(encoded) <= _MAX_MESSAGE_BYTES:
        return s
    # ``encoded`` is a known-valid UTF-8 string sliced at an arbitrary
    # byte offset, so any decode error is confined to an incomplete
    # trailing multi-byte sequence; ``errors="ignore"`` drops exactly
    # that fragment and nothing else.
    return encoded[:_MAX_MESSAGE_BYTES].decode("utf-8", errors="ignore") + "…"


def payload_free_projection(v: Verdict) -> Verdict:
    """§10.3: the payload-free projection of a combined verdict. Drops
    ``transform.value`` (target content by definition), strips
    ``approval`` members, and truncates free-form messages; everything
    else — the bounded, non-target-derived members — passes through.

    Uses the same ``object.__new__`` bypass as :meth:`Verdict.host_error`:
    ``v`` may already carry a reserved ``host_error:*`` reason that the
    normal constructor refuses.
    """
    transform = v.transform
    projected = object.__new__(Verdict)
    object.__setattr__(projected, "decision", v.decision)
    object.__setattr__(projected, "reason", v.reason)
    object.__setattr__(
        projected, "message", _truncate_message(v.message) if v.message is not None else None
    )
    object.__setattr__(
        projected,
        "warnings",
        tuple(
            Warning(
                reason=w.reason,
                message=_truncate_message(w.message) if w.message is not None else None,
            )
            for w in v.warnings
        ),
    )
    object.__setattr__(projected, "approval", {} if v.approval is not None else None)
    object.__setattr__(
        projected,
        "transform",
        None if transform is None else type(transform)(path=transform.path, value=None),
    )
    object.__setattr__(projected, "evidence", v.evidence)
    object.__setattr__(projected, "result_labels", v.result_labels)
    return projected


def _is_context_invalid(v: Verdict) -> bool:
    """Whether ``v`` is already the fail-closed ``context_invalid`` deny
    (avoids double-substitution in :func:`finalize`)."""
    return v.decision is Decision.DENY and v.reason == HostError.CONTEXT_INVALID.value


def finalize(
    ctx: dict[str, Any],
    verdict: Verdict,
    mode: EnforcementMode,
    meta: FinalizeMeta,
) -> InterceptionRecord:
    """Build the :class:`~agent_hooks.InterceptionRecord` for one
    completed emission (§10.3). ``meta.input_identity`` MUST have been
    computed from the context **before** interceptor dispatch;
    ``enforced_identity`` is computed here (default provider) from the
    post-composition context, so the two differ exactly when a
    transform was applied. The record carries the
    :func:`payload_free_projection` of the combined verdict, never the
    verdict verbatim."""
    decided_by = meta.decided_by
    # §10.2/§10.3 defense in depth: an envelope the §4 check rejects
    # MUST NOT earn a record with a normal verdict — emitters validate
    # before dispatch, but finalize re-checks so no third-party binding
    # can produce a plausible record over a partial preimage. The
    # record then carries best-effort envelope fields (``""``/``-1``),
    # null identities, and the fail-closed deny: the §10.3 rejection
    # shape, never a plausible one.
    envelope_invalid: HostErrorException | None = None
    try:
        canonical.validate_envelope(ctx)
    except HostErrorException as e:
        envelope_invalid = e
    if envelope_invalid is not None and not _is_context_invalid(verdict):
        verdict = Verdict.host_error(envelope_invalid.host_error, envelope_invalid.detail)
        decided_by = None
    try:
        ip = _interception_point_of(ctx)
    except HostErrorException:
        ip = InterceptionPoint.AGENT_STARTUP
    session = ctx.get("session")
    raw_session_id = session.get("id") if isinstance(session, dict) else None
    session_id = raw_session_id if isinstance(raw_session_id, str) else ""
    sequence_raw = ctx.get("sequence")
    sequence = (
        sequence_raw if isinstance(sequence_raw, int) and not isinstance(sequence_raw, bool) else -1
    )
    # §10.3: payload-free copies for audit/SIEM correlation. String
    # members only; a malformed envelope simply yields absence.
    timestamp = ctx.get("timestamp")
    timestamp = timestamp if isinstance(timestamp, str) else None
    trace_obj = ctx.get("trace")
    trace: dict[str, str] | None = None
    if isinstance(trace_obj, dict):
        trace_id = trace_obj.get("trace_id")
        span_id = trace_obj.get("span_id")
        trace_id = trace_id if isinstance(trace_id, str) else None
        span_id = span_id if isinstance(span_id, str) else None
        if trace_id is not None or span_id is not None:
            trace = {}
            if trace_id is not None:
                trace["trace_id"] = trace_id
            if span_id is not None:
                trace["span_id"] = span_id

    if envelope_invalid is not None:
        enforced_identity = None
    elif meta.identity_provider == JCS_SHA256 and meta.jcs_input_rejected:
        # The raw-text scan rejected the (FFI-marshalled) context. With
        # a null input_identity this is the pre-dispatch rejection —
        # the emitter already denied. With a present input_identity the
        # *input* was clean, so a fold-applied transform introduced the
        # violation: same §10.3 post-fold rule as the in-memory arm
        # below — fail closed.
        if meta.input_identity is not None and verdict.decision.permits:
            verdict = Verdict.host_error(
                HostError.CONTEXT_INVALID,
                "post-fold context left the I-JSON domain; "
                "string-encode 64-bit identifiers, see spec §4.4",
            )
            decided_by = None
        enforced_identity = None
    elif (
        meta.identity_provider == JCS_SHA256
        and meta.unchanged_since_input
        and meta.input_identity is not None
    ):
        # §10.3: with no fold-applied transform the post-composition
        # bytes are the pre-dispatch bytes — reuse the already-computed
        # input identity (skips a full canonicalize+hash on the allow
        # path). Only when the input identity exists: a None input with
        # a declared jcs provider is the rejection shape.
        enforced_identity = meta.input_identity
    elif meta.identity_provider == JCS_SHA256:
        try:
            enforced_identity = canonical.context_identity(ctx)
        except HostErrorException as e:
            # §10.2/§10.3: the post-fold context left the provider's
            # domain (a transform introduced a non-I-JSON value). The
            # identity chain is broken exactly where a transform
            # changed the action, so the emission fails closed instead
            # of proceeding with a null enforced identity.
            if verdict.decision.permits:
                verdict = Verdict.host_error(e.host_error, e.detail)
                decided_by = None
            enforced_identity = None
    elif meta.identity_provider is not None:
        enforced_identity = meta.enforced_identity
    else:
        enforced_identity = None

    input_identity = None if envelope_invalid is not None else meta.input_identity

    return InterceptionRecord(
        interception_point=ip,
        mode=mode,
        verdict=payload_free_projection(verdict),
        input_identity=input_identity,
        enforced_identity=enforced_identity,
        identity_provider=meta.identity_provider,
        session_id=session_id,
        sequence=sequence,
        timestamp=timestamp,
        trace=trace,
        decided_by=decided_by,
        composition=meta.composition.with_knob_defaults(),
        declaration=meta.declaration,
        verdicts=tuple(meta.verdicts),
        fold_truncated=meta.fold_truncated,
        resolved_by=meta.resolved_by,
        interceptors_registered=meta.interceptors_registered,
    )
