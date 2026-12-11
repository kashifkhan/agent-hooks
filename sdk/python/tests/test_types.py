# Copyright (c) Microsoft. All rights reserved.

"""Unit tests for §5 verdict validation and §3 interception-point properties."""

from __future__ import annotations

from typing import Any

import pytest
from agent_hooks import (
    SPEC_VERSION_DRAFT,
    Decision,
    HostError,
    InterceptionPoint,
    Transform,
    Verdict,
    Warning,
)


class TestInterceptionPoint:
    def test_eight_values(self) -> None:
        assert len(InterceptionPoint) == 8

    @pytest.mark.parametrize("hp", list(InterceptionPoint))
    def test_transform_permitted(self, hp: InterceptionPoint) -> None:
        forbidden = {InterceptionPoint.AGENT_STARTUP, InterceptionPoint.AGENT_SHUTDOWN}
        assert hp.transform_permitted == (hp not in forbidden)


class TestVerdict:
    def test_three_decisions(self) -> None:
        # §5.1: the closed set is three — warn is allow+warnings,
        # escalate is deny+approval.
        assert len(Decision) == 3
        assert {d.value for d in Decision} == {"allow", "deny", "transform"}

    def test_allow_constant(self) -> None:
        from agent_hooks import ALLOW

        assert ALLOW.decision is Decision.ALLOW
        assert ALLOW.decision.permits

    def test_transform_requires_body(self) -> None:
        with pytest.raises(ValueError, match="REQUIRED"):
            Verdict(decision=Decision.TRANSFORM)

    def test_transform_forbidden_on_allow(self) -> None:
        with pytest.raises(ValueError, match="FORBIDDEN"):
            Verdict(decision=Decision.ALLOW, transform=Transform("$target.x", 1))

    def test_approval_only_on_deny(self) -> None:
        with pytest.raises(ValueError, match="approval"):
            Verdict(decision=Decision.ALLOW, approval={})
        v = Verdict(decision=Decision.DENY, approval={})
        assert v.is_liftable
        assert not Verdict(decision=Decision.DENY).is_liftable

    def test_allow_sugar_is_trivial_permit(self) -> None:
        from agent_hooks import ALLOW

        v = Verdict.allow()
        assert v.decision is Decision.ALLOW
        assert v == ALLOW
        assert v.warnings == ()
        assert v.approval is None
        assert not v.is_liftable

    def test_warn_sugar_is_allow_with_warning(self) -> None:
        v = Verdict.warn(reason="pii", message="found ssn")
        assert v.decision is Decision.ALLOW
        assert v.warnings == (Warning(reason="pii", message="found ssn"),)
        assert not v.is_liftable

    def test_deny_sugar_is_final_deny(self) -> None:
        v = Verdict.deny(reason="policy", message="blocked")
        assert v.decision is Decision.DENY
        assert v.reason == "policy"
        assert v.message == "blocked"
        assert v.approval is None
        assert not v.is_liftable

    def test_escalate_sugar_is_liftable_deny(self) -> None:
        v = Verdict.escalate(reason="check")
        assert v.decision is Decision.DENY
        assert v.approval == {}
        assert v.is_liftable

    def test_interceptor_cannot_emit_host_error_reason(self) -> None:
        with pytest.raises(ValueError, match="host_error"):
            Verdict(decision=Decision.DENY, reason="host_error:nope")

    def test_host_error_factory_bypasses_check(self) -> None:
        v = Verdict.host_error(HostError.INTERCEPTOR_FAILED)
        assert v.decision is Decision.DENY
        assert v.reason == "host_error:interceptor_failed"
        assert not v.is_liftable

    def test_host_error_liftable(self) -> None:
        # §7.5 "approval" knob value: the failure is consultable.
        v = Verdict.host_error(HostError.TRANSFORM_CONFLICT, liftable=True)
        assert v.is_liftable

    def test_from_wire_roundtrip(self) -> None:
        wire = {
            "decision": "transform",
            "reason": "redact",
            "transform": {"path": "$target.url", "value": "x"},
            "result_labels": ["pii"],
        }
        v = Verdict.from_wire(wire, SPEC_VERSION_DRAFT)
        assert v.decision is Decision.TRANSFORM
        assert v.transform.path == "$target.url"
        assert v.to_wire()["transform"]["value"] == "x"

    def test_from_wire_warnings_roundtrip(self) -> None:
        v = Verdict.from_wire(
            {"decision": "allow", "warnings": [{"reason": "pii", "message": "m"}]},
            SPEC_VERSION_DRAFT,
        )
        assert v.warnings == (Warning(reason="pii", message="m"),)
        assert v.to_wire()["warnings"] == [{"reason": "pii", "message": "m"}]

    def test_from_wire_liftable_deny(self) -> None:
        assert Verdict.from_wire(
            {"decision": "deny", "approval": {}}, SPEC_VERSION_DRAFT
        ).is_liftable
        assert not Verdict.from_wire({"decision": "deny"}, SPEC_VERSION_DRAFT).is_liftable

    def test_from_wire_rejects_bad_decision(self) -> None:
        with pytest.raises(ValueError):
            Verdict.from_wire({"decision": "maybe"}, SPEC_VERSION_DRAFT)

    @pytest.mark.parametrize("removed", ["warn", "escalate"])
    def test_from_wire_rejects_removed_decisions(self, removed: str) -> None:
        # §5.1: warn and escalate are not wire decisions anymore.
        with pytest.raises(ValueError):
            Verdict.from_wire({"decision": removed}, SPEC_VERSION_DRAFT)

    def test_from_wire_rejects_bad_warnings(self) -> None:
        with pytest.raises(ValueError):
            Verdict.from_wire({"decision": "allow", "warnings": ["x"]}, SPEC_VERSION_DRAFT)
        with pytest.raises(ValueError):
            Verdict.from_wire(
                {"decision": "allow", "warnings": [{"reason": "host_error:x"}]}, SPEC_VERSION_DRAFT
            )

    @pytest.mark.parametrize("reason", ["host_warning:control_failed", "host_warning:x"])
    def test_reserved_warning_is_the_drafts_gate(self, reason: str) -> None:
        # §11.1: under the draft host_warning:* is the host's; an
        # interceptor that writes it spoofs a substitution. 0.1 reserves
        # host_error:* only. The value type carries either; the §5 gate
        # decides under the emitter's version.
        from agent_hooks import SPEC_VERSION_0_1, SPEC_VERSION_DRAFT

        wire = {"decision": "allow", "warnings": [{"reason": reason}]}
        assert Verdict.from_wire(wire, SPEC_VERSION_0_1).warnings[0].reason == reason
        assert Verdict.warn(reason=reason).warnings[0].reason == reason
        with pytest.raises(ValueError, match="host_warning"):
            Verdict.from_wire(wire, SPEC_VERSION_DRAFT)
        with pytest.raises(ValueError, match="host_error"):
            Verdict.warn(reason="host_error:x")
        # A reason that merely starts with the letters is not reserved.
        assert Verdict.warn(reason="host_warnings").warnings[0].reason == "host_warnings"

    def test_control_failure_substitute_shape(self) -> None:
        from agent_hooks import HostWarning, OnError

        v = Verdict.control_failure_substitute("egress", HostError.INTERCEPTOR_TIMEOUT)
        assert v.decision is Decision.ALLOW
        assert v.warnings == (
            Warning(
                reason="host_warning:control_failed",
                message="egress: host_error:interceptor_timeout; host continued",
            ),
        )
        assert v.is_control_failure_substitute
        assert not Verdict.allow().is_control_failure_substitute
        assert v.to_wire() == {
            "decision": "allow",
            "warnings": [
                {
                    "reason": "host_warning:control_failed",
                    "message": "egress: host_error:interceptor_timeout; host continued",
                }
            ],
        }
        # Only the three covered failures have a substitute.
        for covered in (
            HostError.INTERCEPTOR_FAILED,
            HostError.INTERCEPTOR_TIMEOUT,
            HostError.VERDICT_INVALID,
        ):
            assert covered.is_control_failure
        for other in (HostError.CONTEXT_INVALID, HostError.APPROVAL_RESOLVER_FAILED):
            assert not other.is_control_failure
            with pytest.raises(ValueError):
                Verdict.control_failure_substitute("x", other)
        assert HostWarning.CONTROL_FAILED.value == "host_warning:control_failed"
        assert OnError.coerce("continue") is OnError.CONTINUE
        assert OnError.coerce(OnError.DENY) is OnError.DENY
        with pytest.raises(ValueError):
            OnError.coerce("allow")

    def test_from_wire_rejects_approval_on_permit(self) -> None:
        with pytest.raises(ValueError):
            Verdict.from_wire({"decision": "allow", "approval": {}}, SPEC_VERSION_DRAFT)
        with pytest.raises(ValueError):
            Verdict.from_wire({"decision": "deny", "approval": []}, SPEC_VERSION_DRAFT)

    def test_from_wire_rejects_unknown_member(self) -> None:
        with pytest.raises(ValueError, match="unknown member"):
            Verdict.from_wire({"decision": "allow", "surprise": 1}, SPEC_VERSION_DRAFT)
        with pytest.raises(ValueError, match="unknown member"):
            Verdict.from_wire(
                {"decision": "allow", "warnings": [{"reason": "x", "surprise": 1}]},
                SPEC_VERSION_DRAFT,
            )
        with pytest.raises(ValueError, match="unknown member"):
            Verdict.from_wire(
                {
                    "decision": "transform",
                    "transform": {"path": "$target", "value": 1, "surprise": 1},
                },
                SPEC_VERSION_DRAFT,
            )
        with pytest.raises(ValueError, match="unknown member"):
            Verdict.from_wire(
                {"decision": "allow", "evidence": {"artefact": "a", "surprise": 1}},
                SPEC_VERSION_DRAFT,
            )

    def test_from_wire_depth_limit(self) -> None:
        from agent_hooks.canonical import MAX_DEPTH

        nested: Any = "leaf"
        for _ in range(MAX_DEPTH + 1):
            nested = {"k": nested}
        with pytest.raises(ValueError, match="nesting limit"):
            Verdict.from_wire(
                {"decision": "allow", "message": None, "x": nested}, SPEC_VERSION_DRAFT
            )

    @pytest.mark.parametrize(
        ("path", "want"),
        [
            ("$targets.x", HostError.TRANSFORM_INVALID),
            ("$targetfoo", HostError.TRANSFORM_INVALID),
            ("$snapshot.x", HostError.TRANSFORM_TARGET_FORBIDDEN),
            ("$target.", HostError.TRANSFORM_INVALID),
        ],
    )
    def test_gate_and_apply_agree_on_path_language_near_misses(
        self, path: str, want: HostError
    ) -> None:
        # §5.2: near-miss roots the old prefix check (`path.startswith`)
        # would have wrongly accepted; the gate must use the same parser
        # `apply` does and reject them with the matching code.
        from agent_hooks import path as _path

        w = {"decision": "transform", "transform": {"path": path, "value": 1}}
        with pytest.raises(ValueError) as gate:
            Verdict.from_wire(w, SPEC_VERSION_DRAFT)
        assert gate.value.host_error is want  # type: ignore[attr-defined]
        with pytest.raises(ValueError) as apply:
            _path.parse(path)
        assert apply.value.host_error is want  # type: ignore[attr-defined]

    @pytest.mark.parametrize("path", ["$target", "$target.a", "$target[0]", "$policy_target.a"])
    def test_gate_and_apply_agree_on_path_language_accepted(self, path: str) -> None:
        from agent_hooks import path as _path

        w = {"decision": "transform", "transform": {"path": path, "value": 1}}
        Verdict.from_wire(w, SPEC_VERSION_DRAFT)
        _path.parse(path)

    def test_evidence_over_cap_fails_wire_gate(self) -> None:
        from agent_hooks._types import EVIDENCE_MAX_BYTES

        big = "x" * (EVIDENCE_MAX_BYTES + 1)
        with pytest.raises(ValueError, match="exceeds 10240"):
            Verdict.from_wire(
                {"decision": "allow", "evidence": {"artefact": big}}, SPEC_VERSION_DRAFT
            )

    def test_evidence_at_cap_passes(self) -> None:
        from agent_hooks._types import EVIDENCE_MAX_BYTES

        # canonical form: {"artefact":"<pad>"} — 15 bytes of framing.
        pad = "x" * (EVIDENCE_MAX_BYTES - 15)
        Verdict.from_wire({"decision": "allow", "evidence": {"artefact": pad}}, SPEC_VERSION_DRAFT)


class TestControlFailureSubstitute:
    """Mirrors ``ffi_surface.rs``'s ``control_failure_substitute_helper``."""

    def test_builds_verdict_substituted_for_and_notice(self) -> None:
        from agent_hooks._types import control_failure_substitute

        verdict, substituted_for, notice = control_failure_substitute(
            "defender",
            HostError.INTERCEPTOR_FAILED,
            index=2,
            interception_point=InterceptionPoint.PRE_TOOL_CALL,
        )
        assert verdict.decision is Decision.ALLOW
        assert len(verdict.warnings) == 1
        assert verdict.warnings[0].reason == "host_warning:control_failed"
        assert (
            verdict.warnings[0].message == "defender: host_error:interceptor_failed; host continued"
        )
        assert substituted_for == "host_error:interceptor_failed"
        assert notice.interception_point is InterceptionPoint.PRE_TOOL_CALL
        assert notice.index == 2
        assert notice.binding == "defender"
        assert notice.reason == "host_error:interceptor_failed"
        assert notice.message == "defender: host_error:interceptor_failed; host continued"

    @pytest.mark.parametrize(
        "reason",
        [
            HostError.APPROVAL_RESOLVER_FAILED,
            HostError.CONTEXT_INVALID,
            HostError.TRANSFORM_INVALID,
            HostError.NO_INTERCEPTOR,
        ],
    )
    def test_refuses_every_reason_on_error_does_not_cover(self, reason: HostError) -> None:
        from agent_hooks._types import HostErrorException, control_failure_substitute

        with pytest.raises(HostErrorException) as exc:
            control_failure_substitute("b", reason)
        assert exc.value.host_error is HostError.CONTEXT_INVALID

    def test_refuses_an_empty_binding(self) -> None:
        from agent_hooks._types import HostErrorException, control_failure_substitute

        with pytest.raises(HostErrorException):
            control_failure_substitute("", HostError.INTERCEPTOR_TIMEOUT)

    def test_refuses_an_oversized_binding(self) -> None:
        from agent_hooks._types import HostErrorException, control_failure_substitute

        with pytest.raises(HostErrorException):
            control_failure_substitute("x" * 129, HostError.INTERCEPTOR_TIMEOUT)


class TestTransform:
    def test_rejects_foreign_root(self) -> None:
        with pytest.raises(ValueError):
            Transform(path="$snapshot.x", value=1)

    def test_accepts_policy_target_alias(self) -> None:
        Transform(path="$policy_target.x", value=1)
