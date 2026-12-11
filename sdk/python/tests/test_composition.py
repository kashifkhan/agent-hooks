# Copyright (c) Microsoft. All rights reserved.

"""Unit tests for the aggregation primitives in
:mod:`agent_hooks.composition` (§7.3), mirroring ``composition.rs``'s
own ``#[cfg(test)]`` module 1:1."""

from __future__ import annotations

from agent_hooks import SPEC_VERSION_DRAFT, Decision, Transform, Verdict
from agent_hooks.composition import (
    CompositionConfig,
    TransformConflict,
    Winner,
    aggregate_strictest,
    all_denies_liftable,
    is_unanimous_allow,
    severity,
    union_labels,
    union_warnings,
    with_unions,
)


def _transform() -> Verdict:
    return Verdict(decision=Decision.TRANSFORM, transform=Transform("$target.x", 1))


def _deny() -> Verdict:
    return Verdict(decision=Decision.DENY)


def _liftable_deny() -> Verdict:
    return Verdict(decision=Decision.DENY, approval={})


class TestSeverity:
    def test_severity_order(self) -> None:
        assert severity(_deny()) == 3
        assert severity(_liftable_deny()) == 2
        assert severity(_transform()) == 1
        assert severity(Verdict.allow()) == 0


class TestAggregateStrictest:
    def test_strictest_plain_deny_dominates_liftable(self) -> None:
        vs = [_liftable_deny(), _deny()]
        assert aggregate_strictest(vs, False) == Winner(1)

    def test_strictest_block_tie_lowest_index(self) -> None:
        vs = [_deny(), _deny()]
        assert aggregate_strictest(vs, False) == Winner(0)

    def test_parallel_transform_tie_is_conflict(self) -> None:
        vs = [_transform(), Verdict.allow(), _transform()]
        assert aggregate_strictest(vs, False) == TransformConflict((0, 2))

    def test_sequential_transform_tie_last_wins(self) -> None:
        vs = [_transform(), _transform()]
        assert aggregate_strictest(vs, True) == Winner(1)


class TestUnanimousAndLiftable:
    def test_unanimous_and_liftable_checks(self) -> None:
        assert is_unanimous_allow([Verdict.allow(), Verdict.allow()])
        assert not is_unanimous_allow([Verdict.allow(), _transform()])
        assert all_denies_liftable([_liftable_deny(), Verdict.allow()])
        assert not all_denies_liftable([_liftable_deny(), _deny()])


class TestUnions:
    def test_unions_first_seen_order(self) -> None:
        a = Verdict(decision=Decision.ALLOW, result_labels=("l1", "l2"))
        b = Verdict(decision=Decision.ALLOW, result_labels=("l2", "l3"))  # dup warning absent
        d = Verdict(decision=Decision.DENY, result_labels=("dropped",))
        all_v = [a, b, d]
        assert len(union_warnings(all_v)) == 0
        assert union_labels(all_v) == ["l1", "l2", "l3"]  # deny's labels dropped

    def test_with_unions_bypasses_post_init_for_host_error_shapes(self) -> None:
        from agent_hooks._types import HostError

        v = Verdict.host_error(HostError.TRANSFORM_CONFLICT, "boom")
        pool = [_transform(), _transform()]
        combined = with_unions(v, pool)
        assert combined.reason == HostError.TRANSFORM_CONFLICT.value
        assert combined.decision is Decision.DENY


class TestConfigWireNames:
    def test_config_wire_names(self) -> None:
        c = CompositionConfig.default()
        j = c.to_wire()
        assert j["profile"] == "sequential/first_deny"
        assert j["on_approval"] == "stop"


class TestValidate:
    def test_evidence_cap_enforced_by_validate(self) -> None:
        from agent_hooks._types import EVIDENCE_MAX_BYTES, Evidence, HostError

        big = Verdict(
            decision=Decision.DENY,
            evidence=Evidence(artefact="x" * (EVIDENCE_MAX_BYTES + 100)),
        )
        assert big.validate(SPEC_VERSION_DRAFT) is HostError.VERDICT_INVALID

    def test_approval_only_on_deny(self) -> None:
        from agent_hooks._types import HostError

        # __post_init__ already blocks this at normal construction;
        # validate() is defense-in-depth for a verdict built via the
        # bypass construction paths (e.g. _from_core), so simulate one.
        v = Verdict._from_core({"decision": "allow", "approval": {}})
        assert v.validate(SPEC_VERSION_DRAFT) is HostError.VERDICT_INVALID

    def test_reserved_reason_rejected(self) -> None:
        from agent_hooks._types import HostError

        v = Verdict._from_core({"decision": "deny", "reason": "host_error:boom"})
        assert v.validate(SPEC_VERSION_DRAFT) is HostError.VERDICT_INVALID

    def test_valid_verdict_passes(self) -> None:
        assert Verdict.allow().validate(SPEC_VERSION_DRAFT) is None
        assert _deny().validate(SPEC_VERSION_DRAFT) is None
