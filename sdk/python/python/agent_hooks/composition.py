# Copyright (c) Microsoft. All rights reserved.

"""Composition profiles and knobs (§7).

Composition is **host configuration**, never verdict content (§7.1):
the host declares — before dispatch — which profile governs execution
and aggregation, and the profile in effect is recorded on every
interception record (§10.3). The profile set is closed (§7.2).

Aggregation itself — severity-max winner (§7.3), the per-profile
disagreement/transform-conflict knob policy (§7.5), and the §7.3
metadata unions — is a pure-Python port of the Rust core's
``compose_aggregate`` FFI surface, kept 1:1 with ``composition.rs``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent_hooks._types import Verdict, VerdictSummary, Warning


class CompositionProfile(str, Enum):
    """The closed profile set (§7.2)."""

    SEQUENTIAL_FIRST_DENY = "sequential/first_deny"
    SEQUENTIAL_RUN_ALL = "sequential/run_all"
    PARALLEL_STRICTEST = "parallel/strictest"
    PARALLEL_UNANIMOUS = "parallel/unanimous"

    @property
    def is_sequential(self) -> bool:
        """Whether interceptors observe predecessors' transforms (§7.4)
        vs. isolated snapshots (§7.5)."""
        return self in {
            CompositionProfile.SEQUENTIAL_FIRST_DENY,
            CompositionProfile.SEQUENTIAL_RUN_ALL,
        }


class OnApproval(str, Enum):
    """``sequential/first_deny`` knob (§7.4): what a permit resolution
    does to the rest of the fold."""

    #: The resolution becomes the combined verdict; the emission ends
    #: (``fold_truncated: true``).
    STOP = "stop"
    #: The resolution substitutes for the denying interceptor's verdict
    #: and the fold continues.
    RESUME = "resume"


class SynthesisPolicy(str, Enum):
    """``"deny" | "approval"`` knob value (§7.5): synthesize a plain
    deny, or a liftable one and consult the seam."""

    DENY = "deny"
    APPROVAL = "approval"


@dataclass(frozen=True, slots=True)
class CompositionConfig:
    """The composition profile and knobs in effect for one emission
    (§7.1, §10.3). Serialized verbatim into the record's ``composition``
    block."""

    profile: CompositionProfile = CompositionProfile.SEQUENTIAL_FIRST_DENY
    #: ``sequential/first_deny`` only.
    on_approval: OnApproval | None = None
    #: ``parallel/unanimous`` only.
    on_disagreement: SynthesisPolicy | None = None
    #: Parallel profiles only.
    on_transform_conflict: SynthesisPolicy | None = None

    @classmethod
    def default(cls) -> CompositionConfig:
        """The pre-P-003 behaviour: ``sequential/first_deny`` with
        ``on_approval: stop``. A default, not a conformance baseline —
        no profile is mandatory (§7.2, §13.1)."""
        return cls.first_deny(OnApproval.STOP)

    @classmethod
    def first_deny(cls, on_approval: OnApproval = OnApproval.STOP) -> CompositionConfig:
        return cls(profile=CompositionProfile.SEQUENTIAL_FIRST_DENY, on_approval=on_approval)

    @classmethod
    def run_all(cls) -> CompositionConfig:
        return cls(profile=CompositionProfile.SEQUENTIAL_RUN_ALL)

    @classmethod
    def strictest(
        cls, on_transform_conflict: SynthesisPolicy = SynthesisPolicy.DENY
    ) -> CompositionConfig:
        return cls(
            profile=CompositionProfile.PARALLEL_STRICTEST,
            on_transform_conflict=on_transform_conflict,
        )

    @classmethod
    def unanimous(
        cls,
        on_disagreement: SynthesisPolicy = SynthesisPolicy.DENY,
        on_transform_conflict: SynthesisPolicy = SynthesisPolicy.DENY,
    ) -> CompositionConfig:
        return cls(
            profile=CompositionProfile.PARALLEL_UNANIMOUS,
            on_disagreement=on_disagreement,
            on_transform_conflict=on_transform_conflict,
        )

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"profile": self.profile.value}
        if self.on_approval is not None:
            out["on_approval"] = self.on_approval.value
        if self.on_disagreement is not None:
            out["on_disagreement"] = self.on_disagreement.value
        if self.on_transform_conflict is not None:
            out["on_transform_conflict"] = self.on_transform_conflict.value
        return out

    def with_knob_defaults(self) -> CompositionConfig:
        """Fill the §7.2 normative knob defaults for the knobs this
        profile consults (``on_approval: stop``, synthesis knobs:
        ``deny``) and clear knobs the profile never reads, so every
        record carries the resolved configuration (§7.1, §10.3)."""
        P = CompositionProfile
        if self.profile is P.SEQUENTIAL_FIRST_DENY:
            return replace(
                self,
                on_approval=self.on_approval or OnApproval.STOP,
                on_disagreement=None,
                on_transform_conflict=None,
            )
        if self.profile is P.SEQUENTIAL_RUN_ALL:
            return replace(self, on_approval=None, on_disagreement=None, on_transform_conflict=None)
        if self.profile is P.PARALLEL_STRICTEST:
            return replace(
                self,
                on_approval=None,
                on_disagreement=None,
                on_transform_conflict=self.on_transform_conflict or SynthesisPolicy.DENY,
            )
        # PARALLEL_UNANIMOUS
        return replace(
            self,
            on_approval=None,
            on_disagreement=self.on_disagreement or SynthesisPolicy.DENY,
            on_transform_conflict=None,
        )

    @classmethod
    def from_wire(cls, obj: dict[str, Any] | None) -> CompositionConfig:
        """Parse a §10.3 ``composition`` block; ``None`` (absent) means
        the default profile."""
        if obj is None:
            return cls.default()
        knob = {
            k: e(obj[k])
            for k, e in (
                ("on_approval", OnApproval),
                ("on_disagreement", SynthesisPolicy),
                ("on_transform_conflict", SynthesisPolicy),
            )
            if obj.get(k) is not None
        }
        return cls(profile=CompositionProfile(obj["profile"]), **knob)


def severity(v: Verdict) -> int:
    """The §7.3 severity order, fixed by the spec and not
    host-configurable: plain deny (3) > liftable deny (2) > transform
    (1) > allow (0)."""
    from agent_hooks._types import Decision

    if v.decision is Decision.DENY:
        return 2 if v.is_liftable else 3
    if v.decision is Decision.TRANSFORM:
        return 1
    return 0


@dataclass(frozen=True, slots=True)
class Winner:
    """The winning verdict's index in the input slice (§7.3)."""

    index: int


@dataclass(frozen=True, slots=True)
class TransformConflict:
    """≥2 transforms tied at the top under a parallel profile (§7.5):
    transforms produced against the same snapshot do not compose."""

    indices: tuple[int, ...]


#: Outcome of severity-max aggregation (§7.3).
Aggregate = Winner | TransformConflict


def aggregate_strictest(verdicts: Sequence[Verdict], sequential: bool) -> Aggregate:
    """Severity-max winner (§7.3). Ties between block verdicts resolve
    to the lowest index. ``sequential``: ties between transforms
    resolve to the **highest** index — sequential transforms folded
    through and composed, so the last one reflects the cumulative
    state (the §7.4 fold; the §7.3/§7.5 transform-conflict rule
    applies only where transforms cannot compose, i.e. parallel
    snapshots)."""
    assert verdicts, "aggregate_strictest requires a non-empty verdict pool"
    sevs = [severity(v) for v in verdicts]
    top_severity = max(sevs)
    top = [i for i, s in enumerate(sevs) if s == top_severity]
    if top_severity == 1 and len(top) >= 2:
        return Winner(top[-1]) if sequential else TransformConflict(tuple(top))
    return Winner(top[0])


def is_unanimous_allow(verdicts: Sequence[Verdict]) -> bool:
    """``parallel/unanimous`` (§7.5): anything but unanimous ``allow``
    is a disagreement."""
    from agent_hooks._types import Decision

    return all(v.decision is Decision.ALLOW for v in verdicts)


def all_denies_liftable(verdicts: Sequence[Verdict]) -> bool:
    """``run_all``/parallel approval precondition (§7.4-§7.5): the seam
    is consulted only when **every** deny in the emission is liftable
    — a single plain deny makes lifting pointless."""
    from agent_hooks._types import Decision

    return all(v.is_liftable for v in verdicts if v.decision is Decision.DENY)


def union_warnings(verdicts: Sequence[Verdict]) -> list[Warning]:
    """First-seen-ordered union of ``warnings`` from every verdict
    (§7.3)."""
    out: list[Warning] = []
    for v in verdicts:
        for w in v.warnings:
            if w not in out:
                out.append(w)
    return out


def union_labels(verdicts: Sequence[Verdict]) -> list[str]:
    """First-seen-ordered union of ``result_labels`` from every
    **permit** verdict (§7.3; §5.4 drops labels when the emission does
    not proceed)."""
    out: list[str] = []
    for v in verdicts:
        if not v.decision.permits:
            continue
        for label in v.result_labels:
            if label not in out:
                out.append(label)
    return out


def summaries(verdicts: Sequence[Verdict]) -> list[VerdictSummary]:
    """Payload-free per-interceptor summaries for the record (§10.3)."""
    from agent_hooks._types import VerdictSummary

    return [
        VerdictSummary(index=i, decision=v.decision, reason=v.reason)
        for i, v in enumerate(verdicts)
    ]


def summaries_named(
    verdicts: Sequence[Verdict], names: Sequence[str | None]
) -> list[VerdictSummary]:
    """:func:`summaries` with the hosts' payload-free interceptor names
    attached positionally (§10.3)."""
    import dataclasses as _dc

    out = summaries(verdicts)
    return [_dc.replace(s, name=names[s.index] if s.index < len(names) else None) for s in out]


def with_unions(combined: Verdict, pool: Sequence[Verdict]) -> Verdict:
    """Apply the §7.3 metadata unions to a combined verdict: warnings
    from every verdict in the pool; labels only onto a permit
    combination (§5.4 drops labels when the emission does not
    proceed). Bypasses ``__post_init__`` like :meth:`Verdict.host_error`
    — ``combined`` may already carry a reserved ``host_error:*`` reason
    a synthesized deny bypassed, which a ``dataclasses.replace``
    round-trip through ``__init__`` would reject."""
    warnings = tuple(union_warnings(pool)) or combined.warnings
    union_perm = tuple(union_labels(pool)) if combined.decision.permits else ()
    labels = union_perm or combined.result_labels
    if warnings == combined.warnings and labels == combined.result_labels:
        return combined
    nv = object.__new__(type(combined))
    for f in ("decision", "reason", "message", "approval", "transform", "evidence"):
        object.__setattr__(nv, f, getattr(combined, f))
    object.__setattr__(nv, "warnings", warnings)
    object.__setattr__(nv, "result_labels", labels)
    return nv


def compose_aggregate(
    spec: str, config: CompositionConfig, verdicts: Sequence[Verdict]
) -> dict[str, Any]:
    """Pure-Python port of the Rust core's ``compose_aggregate`` FFI
    surface (§7.3-§7.5): severity-max aggregation plus the per-profile
    knob policy, over a verdict pool every entry of which either passes
    the §5 gate (:meth:`Verdict.validate`) or is exactly a
    host-synthesized shape — the §6.3/§7.5 deny with a reserved
    ``host_error:*`` reason and no transform (optionally liftable), or
    the §6.3 substituted allow carrying ``host_warning:control_failed``
    alone. A third-party binding must not be able to aggregate
    un-vetted verdicts; raises :class:`HostErrorException` otherwise.

    Returns the record-shaped payload
    ``{"combined": Verdict, "decided_by": int | None, "consult": bool,
    "apply_transform": bool, "verdicts": list[VerdictSummary]}``.
    """
    from agent_hooks._types import Decision, HostError, HostErrorException, Verdict

    verdicts = list(verdicts)
    if not verdicts:
        raise HostErrorException(HostError.NO_INTERCEPTOR, "empty verdict list")
    for i, v in enumerate(verdicts):
        synthesized_shape = (
            v.decision is Decision.DENY
            and v.reason is not None
            and v.reason.startswith("host_error:")
            and v.transform is None
        ) or v.is_control_failure_substitute
        if not synthesized_shape:
            violation = v.validate(spec)
            if violation is not None:
                raise HostErrorException(violation, f"verdicts[{i}]: fails the §5 gate")

    sequential = config.profile.is_sequential
    combined: Verdict
    decided_by: int | None
    apply_transform: bool

    if config.profile is CompositionProfile.PARALLEL_UNANIMOUS and not is_unanimous_allow(verdicts):
        policy = config.on_disagreement or SynthesisPolicy.DENY
        v = Verdict.host_error(
            HostError.COMPOSITION_DISAGREEMENT,
            "non-unanimous outcome under parallel/unanimous",
            liftable=policy is SynthesisPolicy.APPROVAL,
        )
        combined, decided_by, apply_transform = with_unions(v, verdicts), None, False
    else:
        agg = aggregate_strictest(verdicts, sequential)
        if isinstance(agg, TransformConflict):
            policy = config.on_transform_conflict or SynthesisPolicy.DENY
            detail = f"conflicting transforms from interceptors {list(agg.indices)}"
            v = Verdict.host_error(
                HostError.TRANSFORM_CONFLICT, detail, liftable=policy is SynthesisPolicy.APPROVAL
            )
            combined, decided_by, apply_transform = with_unions(v, verdicts), None, False
        else:
            winner = verdicts[agg.index]
            decided_by = None if winner.decision is Decision.ALLOW else agg.index
            apply_transform = not sequential and winner.decision is Decision.TRANSFORM
            combined = with_unions(winner, verdicts)

    return {
        "combined": combined,
        "decided_by": decided_by,
        "consult": combined.is_liftable,
        "apply_transform": apply_transform,
        "verdicts": summaries(verdicts),
    }
