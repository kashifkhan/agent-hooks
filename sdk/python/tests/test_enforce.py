# Copyright (c) Microsoft. All rights reserved.

"""Unit tests for :mod:`agent_hooks.enforce`, mirroring ``enforce.rs``'s
own ``#[cfg(test)]`` cases 1:1 (transform-context functions and the
``finalize()`` record-building logic)."""

from __future__ import annotations

import pytest
from agent_hooks import canonical
from agent_hooks._types import (
    JCS_SHA256,
    Decision,
    EnforcementMode,
    HostError,
    HostErrorException,
    Transform,
    Verdict,
)
from agent_hooks.composition import OnApproval
from agent_hooks.enforce import (
    FinalizeMeta,
    apply_transform_to_ctx,
    finalize,
    payload_free_projection,
    validate_transform,
)


def _ctx(ip: str, target: object) -> dict[str, object]:
    return {
        "spec": "agent-hooks/0.1",
        "interception_point": ip,
        "timestamp": "2026-01-01T00:00:00Z",
        "sequence": 0,
        "agent": {"id": "a", "framework": "test"},
        "session": {"id": "s"},
        "target": target,
        "tool_call": {"id": "tc-1", "name": "t", "args": target},
    }


def _default_meta(ctx: dict[str, object]) -> FinalizeMeta:
    return FinalizeMeta(
        input_identity=canonical.context_identity(ctx),
        identity_provider=JCS_SHA256,
    )


class TestApplyTransformToCtx:
    def test_transform_applies_and_writes_back(self) -> None:
        c = _ctx("pre_tool_call", {"url": "evil"})
        t = Transform("$target.url", "safe")
        apply_transform_to_ctx(c, t)
        assert c["target"]["url"] == "safe"
        assert c["tool_call"]["args"]["url"] == "safe"

    def test_transform_forbidden_at_startup(self) -> None:
        c = _ctx("agent_startup", {})
        t = Transform("$target.x", 1)
        with pytest.raises(HostErrorException) as exc_info:
            apply_transform_to_ctx(c, t)
        assert exc_info.value.host_error is HostError.TRANSFORM_TARGET_FORBIDDEN

    def test_transform_forbidden_at_shutdown(self) -> None:
        c = _ctx("agent_shutdown", {})
        t = Transform("$target.x", 1)
        with pytest.raises(HostErrorException) as exc_info:
            apply_transform_to_ctx(c, t)
        assert exc_info.value.host_error is HostError.TRANSFORM_TARGET_FORBIDDEN

    def test_unresolvable_path_fails_closed(self) -> None:
        c = _ctx("pre_tool_call", {"url": "evil"})
        t = Transform("$target.missing.x", 0)
        with pytest.raises(HostErrorException) as exc_info:
            apply_transform_to_ctx(c, t)
        assert exc_info.value.host_error is HostError.TRANSFORM_INVALID


class TestValidateTransform:
    def test_evaluate_only_validates_without_applying(self) -> None:
        c = _ctx("pre_tool_call", {"url": "evil"})
        t = Transform("$target.url", "safe")
        validate_transform(c, t)
        assert c["target"]["url"] == "evil"

    def test_evaluate_only_still_fails_on_unresolvable_path(self) -> None:
        c = _ctx("pre_tool_call", {"url": "evil"})
        t = Transform("$target.missing.x", 0)
        with pytest.raises(HostErrorException) as exc_info:
            validate_transform(c, t)
        assert exc_info.value.host_error is HostError.TRANSFORM_INVALID


class TestFinalize:
    def test_record_copies_timestamp_and_echoes_trace(self) -> None:
        c = _ctx("pre_tool_call", {"url": "x"})
        c["trace"] = {"trace_id": "0af7651916cd43dd8448eb211c80319c", "span_id": "b7ad6b7169203331"}
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, _default_meta(c))
        assert r.timestamp == "2026-01-01T00:00:00Z"
        assert r.trace == {
            "trace_id": "0af7651916cd43dd8448eb211c80319c",
            "span_id": "b7ad6b7169203331",
        }
        # wire shape: absent-when-None members
        c2 = _ctx("pre_tool_call", {"url": "x"})
        r2 = finalize(c2, Verdict.allow(), EnforcementMode.ENFORCE, _default_meta(c2))
        wire = r2.to_wire()
        assert "trace" not in wire, "trace absent without context trace"
        assert "timestamp" in wire

    def test_trace_with_foreign_members_only_is_absent(self) -> None:
        c = _ctx("pre_tool_call", {"url": "x"})
        c["trace"] = {"vendor": "x"}
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, _default_meta(c))
        assert r.trace is None

    def test_allow_identities_equal(self) -> None:
        c = _ctx("pre_tool_call", {"url": "x"})
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, _default_meta(c))
        assert r.input_identity == r.enforced_identity
        assert r.input_identity is not None
        assert r.identity_provider == JCS_SHA256
        assert r.proceeds

    def test_null_provider_null_identities(self) -> None:
        c = _ctx("pre_tool_call", {"url": "x"})
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, FinalizeMeta())
        assert r.input_identity is None
        assert r.enforced_identity is None
        assert r.identity_provider is None

    def test_custom_provider_uses_supplied_identity(self) -> None:
        c = _ctx("pre_tool_call", {"url": "x"})
        meta = FinalizeMeta(
            input_identity="host:1", enforced_identity="host:1", identity_provider="host-hash"
        )
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, meta)
        assert r.enforced_identity == "host:1"
        assert r.identity_provider == "host-hash"

    def test_transform_application_changes_enforced_identity(self) -> None:
        c = _ctx("pre_tool_call", {"url": "evil"})
        input_id = canonical.context_identity(c)
        t = Transform("$target.url", "safe")
        apply_transform_to_ctx(c, t)
        v = Verdict(decision=Decision.TRANSFORM, transform=t)
        meta = FinalizeMeta(input_identity=input_id, identity_provider=JCS_SHA256)
        r = finalize(c, v, EnforcementMode.ENFORCE, meta)
        assert r.input_identity != r.enforced_identity

    def test_finalize_records_projected_verdict(self) -> None:
        c = _ctx("pre_tool_call", {"url": "evil"})
        t = Transform("$target.url", "safe")
        apply_transform_to_ctx(c, t)
        v = Verdict(decision=Decision.TRANSFORM, transform=t)
        r = finalize(c, v, EnforcementMode.ENFORCE, FinalizeMeta())
        assert r.verdict.transform is not None
        assert r.verdict.transform.value is None

    def test_post_fold_rejection_fails_closed(self) -> None:
        # §10.3: a transform that pushed the context outside the
        # I-JSON domain must convert the emission to a deny, not
        # proceed with a null enforced identity.
        c = _ctx("pre_tool_call", {"id": 1})
        input_id = canonical.context_identity(c)
        c["target"] = {"id": 9_007_199_254_740_993}
        meta = FinalizeMeta(input_identity=input_id, identity_provider=JCS_SHA256)
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, meta)
        assert not r.proceeds
        assert r.verdict.reason == "host_error:context_invalid"
        assert r.enforced_identity is None
        assert r.input_identity is not None

    def test_envelope_invalid_never_plausible(self) -> None:
        # §10.3: an invalid envelope cannot earn a normal verdict or
        # identities, whatever the caller passed.
        c = _ctx("pre_tool_call", {})
        del c["session"]
        meta = FinalizeMeta(input_identity="sha256:beef", identity_provider=JCS_SHA256)
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, meta)
        assert not r.proceeds
        assert r.verdict.reason == "host_error:context_invalid"
        assert r.input_identity is None
        assert r.enforced_identity is None
        assert r.session_id == ""

    def test_knob_defaults_recorded(self) -> None:
        # §7.2/§10.3: records carry resolved knobs even when the host
        # left them unset.
        c = _ctx("pre_tool_call", {})
        r = finalize(c, Verdict.allow(), EnforcementMode.ENFORCE, _default_meta(c))
        assert r.composition.on_approval is OnApproval.STOP
        assert r.composition.on_disagreement is None


class TestPayloadFreeProjection:
    def test_drops_transform_value_and_strips_approval(self) -> None:
        v = Verdict(
            decision=Decision.TRANSFORM,
            transform=Transform("$target.url", {"secret": "payload"}),
            message="x" * 300,
        )
        p = payload_free_projection(v)
        wire = p.to_wire()
        assert "value" not in wire["transform"]
        assert p.transform is not None
        assert p.transform.path == "$target.url"
        assert p.transform.value is None
        assert p.message is not None
        encoded = p.message.encode("utf-8")
        assert encoded[-len("…".encode()) :] == "…".encode()
        assert len(encoded) <= 256 + len("…".encode())

        d = Verdict(decision=Decision.DENY, reason="r", approval={"ticket": "T-1"})
        pd = payload_free_projection(d)
        assert pd.approval == {}

    def test_truncates_on_char_boundary(self) -> None:
        v = Verdict(decision=Decision.ALLOW, message="é" * 200)  # 400 UTF-8 bytes
        m = payload_free_projection(v).message
        assert m is not None
        encoded = m.encode("utf-8")
        assert len(encoded) <= 256 + len("…".encode())
        assert m.endswith("…")
        assert all(c == "é" or c == "…" for c in m)
