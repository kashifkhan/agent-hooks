# Copyright (c) Microsoft. All rights reserved.

"""CTK engine: scripted interceptor/resolver evaluation and the
``expect`` assertion pass (§13.2). Pure-Python port of the Rust core's
``ctk_engine.rs``.

Kept identical across bindings: dotted-path lookup, rule matching,
sequence checking, per-assertion diffing, required-core context
validation. Language wrappers keep only the ``Harness`` protocol
(native callback into the framework under test) and a thin runner
(``agent_hooks.ctk.runner``) that drives this module.
"""

from __future__ import annotations

from typing import Any

from agent_hooks import canonical
from agent_hooks._types import HostErrorException

_IP = "interception_point"
_REQUIRED_FIELDS: tuple[str, ...] = (
    "spec",
    "interception_point",
    "timestamp",
    "sequence",
    "agent",
    "session",
    "target",
)

_MISSING = object()

# ---- dotted-path lookup ---------------------------------------------------


def _lookup(root: Any, dotted: str) -> Any:
    """Resolve a dotted/bracket path (``a.b[0].c``) against ``root``.
    Returns :data:`_MISSING` when the path does not resolve, so a
    resolved ``null`` is distinguishable from no match."""
    cur = root
    i = 0
    n = len(dotted)
    token_start = 0

    def step(value: Any, key: str) -> Any:
        if isinstance(value, dict):
            return value.get(key, _MISSING)
        return _MISSING

    while i <= n:
        ch = dotted[i] if i < n else "."
        if ch == ".":
            if i > token_start:
                cur = step(cur, dotted[token_start:i])
                if cur is _MISSING:
                    return _MISSING
            token_start = i + 1
        elif ch == "[":
            if i > token_start:
                cur = step(cur, dotted[token_start:i])
                if cur is _MISSING:
                    return _MISSING
            j = dotted.find("]", i)
            if j == -1:
                return _MISSING
            try:
                idx = int(dotted[i + 1 : j])
            except ValueError:
                return _MISSING
            if not isinstance(cur, list) or not (0 <= idx < len(cur)):
                return _MISSING
            cur = cur[idx]
            i = j
            token_start = j + 1
        i += 1
    return cur


def _matches(ctx: Any, predicates: dict[str, Any] | None) -> bool:
    if predicates is None:
        return True
    for path, want in predicates.items():
        got = _lookup(ctx, path)
        if got is _MISSING or got != want:
            return False
    return True


# ---- scripted interceptor / resolver --------------------------------------


def scripted_intercept(rules: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a vector's ``interceptor_script`` against ``ctx``. First
    matching rule wins; unmatched gives ``{"decision": "allow"}``."""
    ip = ctx.get(_IP) if isinstance(ctx.get(_IP), str) else ""
    for rule in rules:
        if rule.get("at") != ip:
            continue
        if _matches(ctx, rule.get("match")):
            fault = rule.get("fault")
            # Fault injection: exercise the §6.3 fail-closed paths.
            if fault == "raise":
                return {"__ctk_fault__": "raise"}
            if fault == "malformed_verdict":
                # §5-invalid shape: transform decision with no body.
                return {"decision": "transform"}
            if fault == "mutate":
                # §7 isolation (TM-05): the wrapper mutates the context
                # object it received in-place, then returns allow; the
                # vector asserts enforcement, identity, and sibling
                # interceptors are unaffected.
                return {"__ctk_fault__": "mutate"}
            if fault == "hang":
                # §6.3: the wrapper's interceptor does not return within
                # the binding's bound (exercises
                # host_error:interceptor_timeout and, under on_error:
                # continue, the substituted allow). The vector sets a
                # small timeout_ms; a wrapper returns allow after the
                # bound plus a grace period so an unbounded host fails
                # the vector instead of hanging it.
                return {"__ctk_fault__": "hang"}
            if fault == "cancel":
                # §6.3/§7: the wrapper drives its managed-interceptor
                # path and reports the typed cancelled outcome, which
                # is deny host_error:interceptor_failed and never
                # continues.
                return {"__ctk_fault__": "cancel"}
            ret = rule.get("return")
            return ret if ret is not None else {"decision": "allow"}
    return {"decision": "allow"}


def scripted_resolve(
    rules: list[dict[str, Any]], ctx: dict[str, Any], context_identity: str
) -> dict[str, Any]:
    """Evaluate a vector's ``approval_script`` against ``ctx`` (the
    ``AgentContext`` inside the ``ApprovalRequest``). Returns
    ``{outcome, context_identity, verdict?}`` echoing the supplied
    identity."""
    for rule in rules:
        if _matches(ctx, rule.get("match")):
            r = rule["resolve"]
            if r.get("fault") == "raise":
                return {"__ctk_fault__": "raise"}
            # identity_override exercises §9 approval_identity_mismatch;
            # echo_recomputed pins the §9 redaction rule: the resolver
            # recomputes the jcs-sha256 identity from the request
            # context it actually received, so a host that computed
            # the request identity over a different (unredacted)
            # context fails the echo.
            if r.get("echo_recomputed") is True:
                try:
                    identity = canonical.context_identity(ctx)
                except Exception:  # noqa: BLE001
                    identity = ""
            else:
                override = r.get("identity_override")
                identity = override if isinstance(override, str) else context_identity
            out: dict[str, Any] = {"outcome": r["outcome"], "context_identity": identity}
            if "verdict" in r:
                out["verdict"] = r["verdict"]
            return out
    return {"outcome": "unresolved", "context_identity": context_identity}


# ---- assertion engine ------------------------------------------------------


def _validate_required(ctx: Any, failures: list[str]) -> None:
    if not isinstance(ctx, dict):
        failures.append("<missing>: context is not an object")
        return
    ip = ctx.get(_IP) if isinstance(ctx.get(_IP), str) else "<missing>"
    for k in _REQUIRED_FIELDS:
        if k not in ctx:
            failures.append(f"{ip}: missing required field {k!r}")
    # §4.1/§4.2 structural validation: the full envelope check the
    # emitters use — required-core types plus per-point conditional
    # fields — so RUNNER.md's "schema-validates recorded contexts"
    # claim is true, not a 7-key presence probe.
    try:
        canonical.validate_envelope(ctx)
    except HostErrorException as e:
        failures.append(f"{ip}: context fails §4 validation: {e.detail}")


def _assert_interceptions(
    expect: dict[str, Any], recorded: list[dict[str, Any]], failures: list[str]
) -> None:
    expected = expect.get("interceptions") or []
    strict = expect.get("sequence_strict", True)
    rec_ips = [c.get(_IP) for c in recorded if isinstance(c.get(_IP), str)]

    pairs: list[tuple[dict[str, Any], dict[str, Any]]]
    if strict:
        exp_ips = [e.get(_IP) for e in expected if isinstance(e.get(_IP), str)]
        if rec_ips != exp_ips:
            failures.append(
                f"interception sequence mismatch:\n  expected {exp_ips!r}\n  got      {rec_ips!r}"
            )
            return
        pairs = list(zip(expected, recorded, strict=False))
    else:
        pairs = []
        ri = 0
        for e in expected:
            want = e.get(_IP) or ""
            while ri < len(recorded) and recorded[ri].get(_IP) != want:
                ri += 1
            if ri >= len(recorded):
                failures.append(f"expected interception point {want!r} not found in sequence")
                return
            pairs.append((e, recorded[ri]))
            ri += 1

    for e, r in pairs:
        if e.get("context_must_validate", True):
            _validate_required(r, failures)
        ip = e.get(_IP) or ""
        preds = e.get("context")
        if isinstance(preds, dict):
            for path, want in preds.items():
                got = _lookup(r, path)
                if got is _MISSING:
                    failures.append(f"{ip}: path {path!r} did not resolve")
                elif got != want:
                    failures.append(f"{ip}: {path} == {got}, want {want}")
        # Whole-context substring assertions (shape-agnostic): pin that
        # content surfaced (in SOME form) or never surfaced (e.g. a
        # §6.1-discarded tool result), without prescribing message
        # layout or payload format. Matched against the serialized
        # recorded context; needles should avoid JSON-escaped
        # characters (quotes, backslashes, control chars).
        must_contain = e.get("context_must_contain")
        must_not_contain = e.get("context_must_not_contain")
        if must_contain is not None or must_not_contain is not None:
            serialized = canonical.canonical_json(r)
            for needle in must_contain or []:
                if needle not in serialized:
                    failures.append(f"{ip}: context does not contain {needle!r} in any form")
            for needle in must_not_contain or []:
                if needle in serialized:
                    failures.append(
                        f"{ip}: context contains {needle!r}, which MUST NOT surface here"
                    )

    absent = expect.get("interceptions_absent")
    if isinstance(absent, list):
        for name in absent:
            if isinstance(name, str) and name in rec_ips:
                failures.append(f"interception point {name!r} was emitted but MUST be absent")


#: The spec-default value for a declarable host posture (§13.1).
#: ``tool_seam_host_error``: §6.2's continue rule is the default
#: reading; "terminate" is the explicitly permitted alternative
#: ("unless the host's own semantics terminate the turn"). ``on_error``:
#: the §6.3 document default for interceptor failures, ``deny`` unless
#: the declaration says ``continue``.
_POSTURE_DEFAULTS: dict[str, str] = {"tool_seam_host_error": "continue", "on_error": "deny"}


def _expected_outcome(expect: dict[str, Any], rr: dict[str, Any], failures: list[str]) -> str:
    """Resolve the expected ``run_outcome`` for this harness's declared
    postures. ``expect.run_outcome`` stays the single value for the
    spec-default posture (so pre-posture runners keep working for
    default-posture hosts); ``expect.run_outcome_by_posture``, where
    present, selects by the posture the runner forwarded in
    ``rr["postures"]`` where the spec permits both behaviors."""
    base = expect.get("run_outcome") or ""
    by = expect.get("run_outcome_by_posture")
    if by is None:
        return base
    posture = by.get("posture") or ""
    default = _POSTURE_DEFAULTS.get(posture)
    if default is None:
        failures.append(f"run_outcome_by_posture names unknown posture {posture!r}")
        return base
    outcomes = by.get("outcomes") or {}
    # Vector-authoring integrity: the default-posture outcome MUST equal
    # run_outcome, or pre-posture runners and posture-aware runners
    # would disagree about the same default-posture host.
    if outcomes.get(default) != base:
        failures.append(
            f"vector error: run_outcome_by_posture.outcomes.{default} must equal "
            f"run_outcome {base!r}"
        )
    declared = (rr.get("postures") or {}).get(posture, default)
    if declared in outcomes:
        return outcomes[declared]
    failures.append(
        f"declared posture {posture}={declared!r} has no outcome in run_outcome_by_posture"
    )
    return base


def _assert_record(expect: dict[str, Any], rr: dict[str, Any], failures: list[str]) -> None:
    want_outcome = _expected_outcome(expect, rr, failures)
    if rr.get("outcome") != want_outcome:
        failures.append(f"run_outcome == {rr.get('outcome')!r}, want {want_outcome!r}")
    if "final_output" in expect:
        want = expect["final_output"]
        if rr.get("final_output") != want:
            failures.append(f"final_output == {rr.get('final_output')!r}, want {want!r}")
    if isinstance(expect.get("tool_invocations"), list):
        want = expect["tool_invocations"]
        if rr.get("tool_invocations") != want:
            failures.append(f"tool_invocations == {rr.get('tool_invocations')!r}, want {want!r}")
    not_invoked = expect.get("tool_not_invoked")
    if isinstance(not_invoked, list):
        invocations = rr.get("tool_invocations") or []
        for name in not_invoked:
            if any(isinstance(inv, dict) and inv.get("name") == name for inv in invocations):
                failures.append(f"tool {name!r} was invoked but MUST NOT be")


def _assert_identities(expect: dict[str, Any], rr: dict[str, Any], failures: list[str]) -> None:
    want_equal = expect.get("identities_equal")
    if not isinstance(want_equal, bool):
        return
    identities = rr.get("identities") or []
    if not identities:
        failures.append("expect.identities_equal is set but harness did not report identities")
        return
    all_equal = all(p.get("input_identity") == p.get("enforced_identity") for p in identities)
    if want_equal and not all_equal:
        diffs = [
            i
            for i, p in enumerate(identities)
            if p.get("input_identity") != p.get("enforced_identity")
        ]
        failures.append(
            "identities_equal: expected input==enforced at every interception, but they "
            f"differ at indices {diffs!r}"
        )
    elif not want_equal and all_equal:
        failures.append(
            "identities_equal: expected input!=enforced at some interception (a transform "
            "was applied), but all pairs are equal"
        )


def _assert_records(expect: dict[str, Any], rr: dict[str, Any], failures: list[str]) -> None:
    """``expect.records``: forward-scan match on ``interception_point``,
    then dotted-path assertions against the wire-shaped record (§10.3).
    A path that does not resolve is a failure — assert only fields the
    record is expected to carry (absent-when-None fields like
    ``fold_truncated`` are simply not asserted when absent). ``present``
    asserts a path resolves without pinning its (possibly dynamic)
    value — e.g. the record ``timestamp``."""
    expected = expect.get("records")
    if not isinstance(expected, list):
        return
    records = rr.get("records") or []
    if not records:
        failures.append("expect.records is set but harness did not report records")
        return
    ri = 0
    for e in expected:
        want_ip = e.get(_IP) or ""
        while ri < len(records) and records[ri].get(_IP) != want_ip:
            ri += 1
        if ri >= len(records):
            failures.append(f"expected record for {want_ip!r} not found in order")
            return
        rec = records[ri]
        preds = e.get("assert")
        if isinstance(preds, dict):
            for path, want in preds.items():
                got = _lookup(rec, path)
                if got is _MISSING:
                    failures.append(f"record[{ri}] {want_ip}: path {path!r} did not resolve")
                elif got != want:
                    failures.append(f"record[{ri}] {want_ip}: {path} == {got}, want {want}")
        absent = e.get("absent")
        if isinstance(absent, list):
            for path in absent:
                got = _lookup(rec, path)
                if got is not _MISSING:
                    failures.append(f"record[{ri}] {want_ip}: {path} present ({got}), want absent")
        present = e.get("present")
        if isinstance(present, list):
            for path in present:
                if _lookup(rec, path) is _MISSING:
                    failures.append(f"record[{ri}] {want_ip}: {path} absent, want present")
        ri += 1


def _assert_load(
    expect: dict[str, Any], recorded: list[dict[str, Any]], rr: dict[str, Any], failures: list[str]
) -> bool:
    """``expect.load`` (§7.7.9). Returns ``True`` when the remaining
    assertions do not apply: a refused load has no run to assert."""
    want = expect.get("load")
    got = rr.get("load")
    if got is None:
        if want is not None:
            failures.append("expect.load is set but the runner reported no load outcome")
            return True
        return False
    # The runner proves the construction paths on every declaration
    # vector; a divergence is always a failure (§7.7.7).
    if got.get("paths_equivalent") is False:
        failures.append(f"construction paths diverged: {got.get('detail') or 'no detail'}")
    if want is None:
        if got.get("outcome") != "accepted":
            failures.append(
                f"declaration refused ({got.get('class') or '?'}) but the vector expects a "
                f"run: {got.get('detail') or ''}"
            )
            return True
        return False
    want_outcome = want.get("outcome", "accepted")
    if got.get("outcome") != want_outcome:
        failures.append(
            f"load.outcome == {got.get('outcome')!r}, want {want_outcome!r} "
            f"({got.get('detail') or ''})"
        )
    if "class" in want and got.get("class") != want["class"]:
        failures.append(
            f"load.class == {got.get('class')!r}, want {want['class']!r} "
            f"({got.get('detail') or ''})"
        )
    if "paths_equivalent" in want:
        pe = want["paths_equivalent"]
        if got.get("paths_equivalent") != pe:
            failures.append(f"load.paths_equivalent == {got.get('paths_equivalent')!r}, want {pe}")
    if want_outcome == "refused":
        # §7.7.6: refusal happens before any emitter exists and leaves
        # no record and no interception.
        if recorded:
            failures.append(
                f"declaration refused but {len(recorded)} interception(s) were recorded"
            )
        if rr.get("records"):
            failures.append(f"declaration refused but {len(rr['records'])} record(s) were produced")
        return True
    return False


def _assert_host_messages(expect: dict[str, Any], rr: dict[str, Any], failures: list[str]) -> None:
    """``expect.host_messages_must_contain`` (§6.3): each needle appears
    in at least one host message the host delivered to the principal."""
    needles = expect.get("host_messages_must_contain")
    if not isinstance(needles, list):
        return
    messages = rr.get("host_messages") or []
    for n in needles:
        if not any(isinstance(m, str) and n in m for m in messages):
            failures.append(
                f"no host message to the principal contains {n!r} (messages: {messages!r})"
            )


def _assert_sequence(recorded: list[dict[str, Any]], failures: list[str]) -> None:
    seq = [c.get("sequence") for c in recorded if isinstance(c.get("sequence"), int)]
    sorted_dedup = sorted(set(seq))
    if seq != sorted(seq) or len(sorted_dedup) != len(recorded):
        failures.append(f"sequence not strictly increasing: {seq!r}")


def should_skip(vector: dict[str, Any], harness_caps: list[str]) -> str | None:
    """Determine whether a vector should be skipped for a harness."""
    needed = vector.get("capabilities") or []
    missing = [c for c in needed if c not in harness_caps]
    return f"missing capabilities: {missing!r}" if missing else None


def assert_vector(
    vector: dict[str, Any], recorded: list[dict[str, Any]], rr: dict[str, Any]
) -> dict[str, Any]:
    """Run the assertion pass for one vector. ``recorded`` is the list of
    ``AgentContext`` values the harness passed to the interceptor, in
    order. Returns a wire-shaped ``VectorResult`` dict with ``status``
    ``"pass"`` or ``"fail"``."""
    vid = vector.get("id") or ""
    title = vector.get("title") or ""
    part = vector.get("part") or ""
    expect = vector.get("expect") or {}

    failures: list[str] = []
    if _assert_load(expect, recorded, rr, failures):
        return {
            "id": vid,
            "title": title,
            "part": part,
            "status": "pass" if not failures else "fail",
            "detail": "",
            "failures": failures,
        }
    _assert_interceptions(expect, recorded, failures)
    _assert_record(expect, rr, failures)
    _assert_records(expect, rr, failures)
    _assert_host_messages(expect, rr, failures)
    _assert_sequence(recorded, failures)
    _assert_identities(expect, rr, failures)

    return {
        "id": vid,
        "title": title,
        "part": part,
        "status": "pass" if not failures else "fail",
        "detail": "",
        "failures": failures,
    }
