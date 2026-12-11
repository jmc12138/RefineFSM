"""§5.4 RFC compliance checking over probe records B and the learned FSM.

Three rule families (configs/paper_rules/*.yaml or .json):

- ``field_rules``      : legal value ranges/alert requirements for a field.
  A finding's scope is the representative's represented *set*, not a single
  value: e.g. the whole complement of the legal ContentType set is silent.
- ``transition_rules`` : preconditions on a learned transition (e.g. an
  unsolicited client Certificate, a post-handshake CertificateRequest
  consumed by a bare Finished).
- ``replay_rules``     : cross-session replay checks (0-RTT early data).

A violation must cite a rule id, a verbatim RFC clause and concrete
evidence (a B record / edge / replay result).  ``native_confirm`` is left to
the target adapters (they own the uninstrumented replay binaries).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field as dc_field
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple

from .partition import PartitionResult, RepresentedSet

__all__ = [
    "FieldRule",
    "TransitionRule",
    "ReplayRule",
    "RulePack",
    "Finding",
    "ComplianceChecker",
]


def _ranges(raw) -> tuple:
    return tuple((int(a), int(b)) for a, b in (raw or ()))


@dataclass(frozen=True)
class FieldRule:
    id: str
    protocol: str
    field: str
    legal: Tuple[Tuple[int, int], ...]
    message: Optional[str] = None
    required_alert: Optional[str] = None
    fatal: bool = True
    clause: Optional[dict] = None
    description: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping) -> "FieldRule":
        return cls(
            id=str(raw["id"]), protocol=str(raw.get("protocol", "")),
            field=str(raw["field"]),
            legal=_ranges(raw.get("legal")),
            message=raw.get("message"),
            required_alert=raw.get("required_alert"),
            fatal=bool(raw.get("fatal", True)),
            clause=raw.get("clause"),
            description=str(raw.get("description", "")))


@dataclass(frozen=True)
class TransitionRule:
    id: str
    protocol: str
    symbol: str
    precondition: dict
    expected: Optional[str] = None
    clause: Optional[dict] = None
    description: str = ""
    violation_when: Optional[dict] = None

    @classmethod
    def from_dict(cls, raw: Mapping) -> "TransitionRule":
        pre = raw.get("precondition", {})
        if isinstance(pre, str):
            pre = {"expr": pre}
        vw = raw.get("violation_when")
        if isinstance(vw, dict):
            vw = dict(vw)
        return cls(
            id=str(raw["id"]), protocol=str(raw.get("protocol", "")),
            symbol=str(raw["symbol"]), precondition=dict(pre),
            expected=raw.get("expected"), clause=raw.get("clause"),
            description=str(raw.get("description", "")),
            violation_when=vw)


@dataclass(frozen=True)
class ReplayRule:
    id: str
    protocol: str
    sequence: Tuple[str, ...]
    repeat: int = 2
    expect: str = "reject"
    clause: Optional[dict] = None
    description: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping) -> "ReplayRule":
        return cls(
            id=str(raw["id"]), protocol=str(raw.get("protocol", "")),
            sequence=tuple(raw.get("sequence") or ()),
            repeat=int(raw.get("repeat", 2)),
            expect=str(raw.get("expect", "reject")),
            clause=raw.get("clause"),
            description=str(raw.get("description", "")))


@dataclass(frozen=True)
class RulePack:
    protocol: str
    field_rules: Tuple[FieldRule, ...] = ()
    transition_rules: Tuple[TransitionRule, ...] = ()
    replay_rules: Tuple[ReplayRule, ...] = ()

    @classmethod
    def from_dict(cls, raw: Mapping) -> "RulePack":
        return cls(
            protocol=str(raw.get("protocol", "")),
            field_rules=tuple(FieldRule.from_dict(r)
                              for r in raw.get("field_rules", ())),
            transition_rules=tuple(TransitionRule.from_dict(r)
                                   for r in raw.get(
                                       "transition_rules", ())),
            replay_rules=tuple(ReplayRule.from_dict(r)
                               for r in raw.get("replay_rules", ())))

    @classmethod
    def load(cls, path: str) -> "RulePack":
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        if path.endswith((".yaml", ".yml")):
            try:
                import yaml  # type: ignore
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "PyYAML is required for YAML rule packs") from exc
            raw = yaml.safe_load(text)
        else:
            raw = json.loads(text)
        return cls.from_dict(raw)


@dataclass
class Finding:
    rule_id: str
    kind: str                  # field | transition | replay
    verdict: str               # violation | compliant | abstained
    protocol: str
    target: str = ""
    q: str = ""
    alpha: str = ""
    field: Optional[str] = None
    legal: Tuple[Tuple[int, int], ...] = ()
    illegal_scope: Tuple[Tuple[int, int], ...] = ()
    confidence: str = ""
    observed: Optional[str] = None
    representative: Optional[int] = None
    evidence: dict = dc_field(default_factory=dict)
    clause: Optional[dict] = None
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id, "kind": self.kind,
            "verdict": self.verdict, "protocol": self.protocol,
            "target": self.target, "q": self.q, "alpha": self.alpha,
            "field": self.field,
            "legal": [list(r) for r in self.legal],
            "illegal_scope": [list(r) for r in self.illegal_scope],
            "confidence": self.confidence, "observed": self.observed,
            "representative": self.representative,
            "evidence": self.evidence, "clause": self.clause,
            "note": self.note,
        }


def _interval_intersection(a: Sequence[Tuple[int, int]],
                           b: Sequence[Tuple[int, int]]) -> list:
    out = []
    for lo1, hi1 in a:
        for lo2, hi2 in b:
            lo, hi = max(lo1, lo2), min(hi1, hi2)
            if lo <= hi:
                out.append((lo, hi))
    return out


def _complement(ranges: Sequence[Tuple[int, int]],
                lo: int, hi: int) -> list:
    """Complement of ``ranges`` inside [lo, hi]."""
    out = []
    cur = lo
    for a, b in sorted(ranges):
        if b < cur:
            continue
        if a > hi:
            break
        if a > cur:
            out.append((cur, min(hi, a - 1)))
        cur = max(cur, b + 1)
        if cur > hi:
            break
    if cur <= hi:
        out.append((cur, hi))
    return out


def _matches(out: Optional[str], err: object,
             required: Optional[str]) -> bool:
    if required is None:
        return False
    text = f"{out or ''}|{err!r}"
    return required.lower() in text.lower()


class ComplianceChecker:
    def __init__(self, pack: RulePack, target: str = "") -> None:
        self.pack = pack
        self.target = target

    # -- B records + representative sets --------------------------------
    def check_records(
            self,
            records: Iterable,
            partitions: Iterable[PartitionResult]) -> list[Finding]:
        """Check field-domain rules over B and Algorithm 2's sets.

        ``records`` is a BRecordSet (or any iterable of BRecord-like
        objects); ``partitions`` are the Algorithm 2 results.
        """
        records = list(records)
        by_key = {(p.q, p.alpha, p.field): p for p in partitions}
        findings: list[Finding] = []
        for rule in self.pack.field_rules:
            for (q, alpha, field), part in sorted(by_key.items(),
                                                  key=lambda kv: str(kv[0])):
                if field != rule.field:
                    continue
                if rule.message is not None and alpha != rule.message:
                    continue
                reported = set()
                for rs in part.sets:
                    illegal = _interval_intersection(
                        rs.intervals,
                        _complement(rule.legal,
                                    part.domain[0], part.domain[1]))
                    if not illegal:
                        continue
                    ok = _matches(rs.signature.out,
                                  rs.signature.err, rule.required_alert)
                    verdict = "compliant" if ok else "violation"
                    key = (rule.id, q, alpha, tuple(illegal),
                           rs.signature.key())
                    if key in reported:
                        continue
                    reported.add(key)
                    evidence = self._record_evidence(
                        records, q, alpha, field, illegal)
                    findings.append(Finding(
                        rule_id=rule.id, kind="field", verdict=verdict,
                        protocol=rule.protocol or self.pack.protocol,
                        target=self.target, q=q, alpha=alpha,
                        field=field, legal=rule.legal,
                        illegal_scope=tuple(illegal),
                        confidence=rs.confidence,
                        observed=rs.signature.out,
                        representative=rs.representative,
                        evidence=evidence, clause=rule.clause,
                        note=("illegal values ride the representative's "
                              "set with non-compliant behavior"
                              if verdict == "violation" else "")))
                if not any(f.rule_id == rule.id and f.q == q
                           and f.alpha == alpha for f in findings):
                    # No class intersects the illegal domain: compliant,
                    # provided a partition exists (otherwise abstain).
                    findings.append(Finding(
                        rule_id=rule.id, kind="field",
                        verdict="compliant" if part.sets else "abstained",
                        protocol=rule.protocol or self.pack.protocol,
                        target=self.target, q=q, alpha=alpha,
                        field=field, legal=rule.legal,
                        evidence={"partition_sets": len(part.sets)},
                        clause=rule.clause))
        return findings

    @staticmethod
    def _record_evidence(records, q, alpha, field,
                         illegal: Sequence[Tuple[int, int]]) -> dict:
        for rec in records:
            if rec.q != q or rec.alpha != alpha:
                continue
            if len(rec.changes) != 1:
                continue
            change = rec.changes[0]
            if change.get("field") != field:
                continue
            try:
                value = int.from_bytes(bytes.fromhex(change["value"]),
                                       "big")
            except (ValueError, TypeError):
                continue
            if any(lo <= value <= hi for lo, hi in illegal):
                return {"probe_record": rec.to_dict(), "value": value}
        return {}

    # -- learned FSM ----------------------------------------------------
    @staticmethod
    def _looks_rejected(out) -> bool:
        text = str(out or "").lower()
        return any(k in text for k in (
            "alert", "error", "unexpected", "closed", "reject",
            "failed", "crashed", "budget", "refus", "out_of_order",
            "unknown_record_type", "duplicate_msg", "side_error",
            "err-", "incomplete_data", "decode_error", "no_change_cipher",
            "sanity", "bad_record", "io_blocked", "no_response", "timeout"))

    # -- learned FSM ----------------------------------------------------
    def check_machine(
            self,
            hypothesis: Mapping,
            context_fn: Optional[Callable[[dict], Mapping]] = None
            ) -> list[Finding]:
        """Check transition preconditions on the learned Mealy machine.

        ``context_fn(edge)`` returns the source-state context (e.g.
        ``{"server_sent_certificate_request": False}``).  A rule's
        ``precondition`` is a dict of ``{key: expected}``; a transition is
        a violation when any expected key is present and differs.  If the
        rule declares ``expected: reject``, a transition whose observed
        output is itself a rejection is compliant (the implementation did
        not accept the unexpected message).
        """
        findings: list[Finding] = []
        alphabet = hypothesis.get("alphabet", {})
        member_class = {m: c for c, members in alphabet.items()
                        for m in members}
        for rule in self.pack.transition_rules:
            if rule.symbol not in member_class:
                continue
            cls = member_class[rule.symbol]
            for edge in hypothesis.get("edges", ()):
                if edge.get("class") != cls:
                    continue
                ctx = dict(context_fn(edge)) if context_fn else {}
                if rule.violation_when is not None:
                    # Explicit violation context: the rule is applicable
                    # ONLY when every condition holds; an accepted edge is
                    # then the violation, a rejected one is compliant.
                    if not all(k in ctx and ctx[k] == v
                               for k, v in rule.violation_when.items()):
                        continue
                    rejected = (rule.expected == "reject"
                                and self._looks_rejected(
                                    edge.get("output")))
                    findings.append(Finding(
                        rule_id=rule.id, kind="transition",
                        verdict=("compliant" if rejected else "violation"),
                        protocol=rule.protocol or self.pack.protocol,
                        target=self.target, q=str(edge.get("from", "")),
                        alpha=rule.symbol, field=None,
                        observed=str(edge.get("output", "")),
                        evidence={"edge": dict(edge), "context": ctx,
                                  "violation_when": dict(rule.violation_when),
                                  "rejected": rejected},
                        clause=rule.clause,
                        note=("transition rejected -> compliant"
                              if rejected else
                              "violation context satisfied and the "
                              "transition was accepted")))
                    continue
                bad = [k for k, v in rule.precondition.items()
                       if k != "expr" and k in ctx and ctx[k] != v]
                if "expr" in rule.precondition:
                    if not self._eval_expr(rule.precondition["expr"], ctx):
                        bad.append("expr")
                if bad:
                    rejected = (rule.expected == "reject"
                                and self._looks_rejected(
                                    edge.get("output")))
                    verdict = "compliant" if rejected else "violation"
                    findings.append(Finding(
                        rule_id=rule.id, kind="transition",
                        verdict=verdict,
                        protocol=rule.protocol or self.pack.protocol,
                        target=self.target, q=str(edge.get("from", "")),
                        alpha=rule.symbol, field=None,
                        observed=str(edge.get("output", "")),
                        evidence={"edge": dict(edge), "context": ctx,
                                  "failed": bad,
                                  "rejected": rejected},
                        clause=rule.clause,
                        note=("transition rejected -> compliant"
                              if rejected else
                              "transition precondition not satisfied")))
                else:
                    findings.append(Finding(
                        rule_id=rule.id, kind="transition",
                        verdict="compliant",
                        protocol=rule.protocol or self.pack.protocol,
                        target=self.target, q=str(edge.get("from", "")),
                        alpha=rule.symbol,
                        evidence={"edge": dict(edge)},
                        clause=rule.clause))
        return findings

    @staticmethod
    def _eval_expr(expr: str, ctx: Mapping) -> bool:
        m = re.match(r"^\s*(\w+)\s*(==|!=)\s*(\w+)\s*$", expr)
        if not m:
            return True  # unsupported expression -> do not invent a violation
        key, op, raw = m.groups()
        if key not in ctx:
            return True
        want = raw.lower() in ("true", "1", "yes")
        if raw.lower() in ("false", "0", "no"):
            want = False
        elif raw.isdigit():
            want = int(raw)
        got = ctx[key]
        return (got == want) if op == "==" else (got != want)

    # -- replay ---------------------------------------------------------
    def check_replay(self, adapter) -> list[Finding]:
        findings: list[Finding] = []
        replay_fn = getattr(adapter, "replay_scenario", None)
        for rule in self.pack.replay_rules:
            if not callable(replay_fn):
                findings.append(Finding(
                    rule_id=rule.id, kind="replay", verdict="abstained",
                    protocol=rule.protocol or self.pack.protocol,
                    target=self.target, evidence={},
                    clause=rule.clause,
                    note="adapter has no replay_scenario"))
                continue
            result = replay_fn(rule) or {}
            observed = str(result.get("observed", "abstained"))
            verdict = ("compliant" if observed == rule.expect
                       else ("violation" if observed != "abstained"
                             else "abstained"))
            findings.append(Finding(
                rule_id=rule.id, kind="replay", verdict=verdict,
                protocol=rule.protocol or self.pack.protocol,
                target=self.target, observed=observed,
                evidence=result, clause=rule.clause))
        return findings
