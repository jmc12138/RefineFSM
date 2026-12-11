"""Target adapter protocol for the paper method.

A target adapter is the only place that knows how to:

- enumerate the standard-handshake states ``Q0`` and their access prefixes
  (Algorithm 1's ``q``);
- build a plaintext message template per alphabet symbol (``MessageSpec``);
- execute one ``Probe(q, m')``: restore the session to ``q`` (fork snapshot
  where safe, ``NEW`` + access replay otherwise), encrypt/MAC the plaintext
  under the *current* session keys, send it, and return the immediate
  external response plus the projected ``V_state`` snapshot;
- register a representative symbol, so the learner's dispatch of
  ``alpha[r_i]`` rebuilds the plaintext with the field override and encrypts
  it under the live session.

The protocol is deliberately duck-typed; ``typing.Protocol`` is used only
for documentation and static checking.  Core code never imports
``scripts/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Tuple

from .messages import MessageSpec, Mutation

__all__ = [
    "ProbeObservation",
    "IsolateResult",
    "PaperTarget",
    "TARGET_REGISTRY",
    "register_target",
    "get_target",
]


@dataclass(frozen=True)
class ProbeObservation:
    """One probe result.

    ``sigma`` is the projected V_state snapshot as a stable hex/string; it
    is the paper's ``sigma_m``.  ``raw_var`` keeps the unprojected dump for
    artifacts.  ``out``/``err`` are canonical external observations (never
    raw random bytes).
    """

    out: str
    err: object = None
    sigma: str = ""
    raw_var: Optional[str] = None
    sent: Optional[str] = None
    restore_mode: str = "replay"
    run_id: Optional[int] = None

    def signature(self):
        from .partition import Signature
        return Signature(out=str(self.out), err=repr(self.err)
                         if self.err is not None else "",
                         sigma=str(self.sigma))

    def to_dict(self) -> dict:
        return {"out": self.out, "err": self.err, "sigma": self.sigma,
                "raw_var": self.raw_var, "sent": self.sent,
                "restore_mode": self.restore_mode, "run_id": self.run_id}


@dataclass(frozen=True)
class IsolateResult:
    """The decisive field(s)/value(s) found by Algorithm 1's complement test.

    Supports both single-field isolation (default) and budgeted pairwise
    fallback when a multi-field joint guard requires reverting two fields
    simultaneously to restore ``sigma_pre``.
    """

    field: str
    value: int
    baseline_value: int
    trials: Tuple[dict, ...] = field(default_factory=tuple)
    contested: Tuple[str, ...] = field(default_factory=tuple)
    secondary_field: Optional[str] = None
    secondary_value: Optional[int] = None
    secondary_baseline: Optional[int] = None
    isolation_mode: str = "single"

    @property
    def is_pairwise(self) -> bool:
        return self.isolation_mode == "pairwise" and self.secondary_field is not None

    @property
    def field_values(self) -> Tuple[Tuple[str, int], ...]:
        if self.is_pairwise and self.secondary_field is not None and self.secondary_value is not None:
            return ((self.field, self.value), (self.secondary_field, self.secondary_value))
        return ((self.field, self.value),)

    def to_dict(self) -> dict:
        out = {"field": self.field, "value": self.value,
               "baseline_value": self.baseline_value,
               "trials": list(self.trials),
               "contested": list(self.contested),
               "isolation_mode": self.isolation_mode}
        if self.secondary_field is not None:
            out["secondary_field"] = self.secondary_field
            out["secondary_value"] = self.secondary_value
            out["secondary_baseline"] = self.secondary_baseline
        return out


class PaperTarget(Protocol):
    """Duck-typed target contract (see module docstring)."""

    name: str
    protocol: str
    role: str

    def q0_accesses(self) -> dict[str, tuple[str, ...]]:
        """Standard handshake state id -> access prefix of symbol names."""
        ...

    def sigma0(self) -> list[str]:
        """Initial standard-handshake alphabet (Algorithm 1's Sigma_0)."""
        ...

    def message_model(self, alpha: str) -> MessageSpec:
        """Plaintext template + mutable field table for message ``alpha``."""
        ...

    def baseline(self, q: str, alpha: str) -> bytes:
        """Algorithm 1's Baseline(q, alpha)."""
        ...

    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        """Algorithm 1's Probe(q, m'): restore q, encrypt/send, observe."""
        ...

    def sigma_pre(self, q: str) -> str:
        """V_state snapshot at q before sending a probe."""
        ...

    def register_representative(self, symbol) -> None:
        """Make ``alpha[r_i]`` dispatchable in subsequent learner runs."""
        ...

    def restore_mode(self) -> str:
        """'fork', 'replay' or 'snapshot' — the actual restore mechanism."""
        ...

    def state_variables(self) -> list[str]:
        """Names of the projected V_state fields."""
        ...


TARGET_REGISTRY: dict[str, type] = {}


def register_target(name: str):
    """Decorator registering a target adapter class under ``name``."""
    def deco(cls):
        TARGET_REGISTRY[name] = cls
        return cls
    return deco


def get_target(name: str) -> type:
    if name not in TARGET_REGISTRY:
        raise KeyError(
            f"unknown paper target {name!r}; known: "
            f"{sorted(TARGET_REGISTRY)}")
    return TARGET_REGISTRY[name]
