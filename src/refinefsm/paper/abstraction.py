"""Explicit bounded state-variable abstraction for Assumption 3 finiteness.

Guarantees |Dom_abs(v)| <= k_cap for every monitored state variable v in V_state,
preserving finite-step termination of L* observation-table expansion even if a
monitored field takes numeric or unexpectedly large values:

  - Booleans: identity mapping {"0", "1"}.
  - Finite enums: identity mapping up to k_cap, overflow bucket "__OVERFLOW__".
  - Numeric/counter variables with AST dispatcher comparison thresholds
    (c_1 < c_2 < ... < c_m): predicate-aligned interval equivalence classes
    (<c_1, ==c_1, (c_1,c_2), ..., >c_m), capped at k_cap via "__OVERFLOW__".
  - Fallback integer/unannotated fields: retain first (k_cap - 1) distinct
    observed values verbatim and map all further distinct values to "__OVERFLOW__".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "OVERFLOW_BUCKET",
    "BoundedDomainSpec",
    "abstract_state_value",
    "StateSnapshotAbstractor",
]

OVERFLOW_BUCKET = "__OVERFLOW__"


@dataclass(frozen=True)
class BoundedDomainSpec:
    """Abstraction policy for one monitored state variable v in V_state."""

    name: str
    kind: str = "auto"  # "bool" | "enum" | "interval" | "auto"
    k_cap: int = 16
    thresholds: Tuple[int, ...] = ()
    enum_values: Tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.k_cap < 2:
            raise ValueError(f"k_cap must be >= 2 for {self.name}, got {self.k_cap}")


def _interval_class(val: int, thresholds: Sequence[int], k_cap: int) -> str:
    """Map integer `val` to a predicate-aligned interval class."""
    # Bound number of thresholds so total classes (2*m + 1) <= k_cap
    max_t = max(1, (k_cap - 2) // 2)
    ts = sorted(set(int(c) for c in thresholds))[:max_t]
    if not ts:
        return str(val)
    if val < ts[0]:
        return f"(-inf,{ts[0]})"
    for i, c in enumerate(ts):
        if val == c:
            return f"=={c}"
        if i + 1 < len(ts) and c < val < ts[i + 1]:
            return f"({c},{ts[i + 1]})"
    return f"({ts[-1]},+inf)"


def abstract_state_value(
    var: str,
    val: Any,
    k_cap: int = 16,
    *,
    kind: str = "auto",
    thresholds: Sequence[int] = (),
    enum_values: Sequence[Any] = (),
    seen_values: Optional[List[Any]] = None,
) -> str:
    """Explicit bounded abstraction function alpha_v(val) with |Dom_abs(v)| <= k_cap.

    Args:
        var: State variable name.
        val: Raw concrete value observed in snapshot sigma(V_state).
        k_cap: Hard upper bound on abstract domain cardinality (>= 2).
        kind: "bool", "enum", "interval", or "auto".
        thresholds: Sorted dispatcher predicate constants for interval abstraction.
        enum_values: Known legal enum domain values (identity up to k_cap - 1).
        seen_values: Optional mutable list tracking observed concrete values for
            stateful capping when `kind` is "auto"/"enum" without explicit domain.
    """
    if k_cap < 2:
        raise ValueError(f"k_cap must be >= 2 for {var}, got {k_cap}")

    # 1. Booleans: exact identity (cardinality 2 <= k_cap)
    if kind == "bool" or isinstance(val, bool):
        return "1" if bool(val) else "0"

    # 2. Predicate-aligned interval abstraction for numeric/counter fields
    if (kind == "interval" or (kind == "auto" and thresholds)) and isinstance(val, int):
        cls = _interval_class(val, thresholds, k_cap)
        if seen_values is not None:
            if cls not in seen_values:
                if len(seen_values) < k_cap - 1:
                    seen_values.append(cls)
                else:
                    return OVERFLOW_BUCKET
        return cls

    # 3. Finite enum domain: identity on known enum values (up to k_cap - 1)
    if kind == "enum" and enum_values:
        allowed = list(enum_values)[:k_cap - 1] if len(enum_values) >= k_cap else list(enum_values)
        if val in allowed:
            return str(val)
        return OVERFLOW_BUCKET

    # 4. General bounded identity + overflow bucket
    sval = str(val)
    if seen_values is not None:
        if sval in seen_values:
            return sval
        if len(seen_values) < k_cap - 1:
            seen_values.append(sval)
            return sval
        return OVERFLOW_BUCKET

    # Stateless integer fallback if no seen_values tracker provided
    if isinstance(val, int):
        if 0 <= val < k_cap - 1:
            return str(val)
        return OVERFLOW_BUCKET
    return sval


class StateSnapshotAbstractor:
    """Stateful bounded abstractor over full state-variable snapshots sigma(V_state)."""

    def __init__(
        self,
        specs: Optional[Mapping[str, BoundedDomainSpec]] = None,
        *,
        default_k_cap: int = 16,
    ) -> None:
        if default_k_cap < 2:
            raise ValueError(f"default_k_cap must be >= 2, got {default_k_cap}")
        self.specs: Dict[str, BoundedDomainSpec] = dict(specs or {})
        self.default_k_cap = int(default_k_cap)
        self._seen: Dict[str, List[Any]] = {}
        self.observed_raw: Dict[str, set] = {}
        self.observed_abstract: Dict[str, set] = {}
        self.overflow_counts: Dict[str, int] = {}

    def abstract_value(self, var: str, val: Any) -> str:
        spec = self.specs.get(var)
        k_cap = spec.k_cap if spec else self.default_k_cap
        kind = spec.kind if spec else "auto"
        thresholds = spec.thresholds if spec else ()
        enum_values = spec.enum_values if spec else ()

        self.observed_raw.setdefault(var, set()).add(val)
        tracker = self._seen.setdefault(var, [])
        abs_val = abstract_state_value(
            var, val, k_cap=k_cap, kind=kind,
            thresholds=thresholds, enum_values=enum_values,
            seen_values=tracker,
        )
        self.observed_abstract.setdefault(var, set()).add(abs_val)
        if abs_val == OVERFLOW_BUCKET:
            self.overflow_counts[var] = self.overflow_counts.get(var, 0) + 1
        return abs_val

    def abstract_snapshot(self, snapshot: Mapping[str, Any]) -> Dict[str, str]:
        return {k: self.abstract_value(k, snapshot[k]) for k in sorted(snapshot)}

    def abstract_key(self, snapshot: Mapping[str, Any]) -> str:
        ab = self.abstract_snapshot(snapshot)
        return "|".join(f"{k}={ab[k]}" for k in sorted(ab))

    def domain_report(self) -> Dict[str, Dict[str, Any]]:
        report: Dict[str, Dict[str, Any]] = {}
        for var in sorted(self.observed_raw):
            spec = self.specs.get(var)
            k_cap = spec.k_cap if spec else self.default_k_cap
            abs_dom = sorted(self.observed_abstract.get(var, ()))
            report[var] = {
                "raw_cardinality": len(self.observed_raw[var]),
                "abstract_cardinality": len(abs_dom),
                "k_cap": k_cap,
                "within_cap": len(abs_dom) <= k_cap,
                "overflow_events": self.overflow_counts.get(var, 0),
                "abstract_domain": abs_dom,
            }
        return report
