"""PropertyEngine (doc 7.1 / stage 4): instantiate property templates from
reviewed configs and keep their provenance.

Properties are safety invariants over model transitions with an explicit RFC
source, applicable version/mode, environment assumptions and an event mapping.
The LLM may propose clause-to-event mappings, but property instantiation here
is config-driven: nothing is auto-generated and self-verified (doc 6.2).

Check semantics (safety fragment, explicit-state):

    violation  iff  a reachable transition instance t exists with
                    t.event == P.event
                    and outputs(t) intersects P.forbid_outputs
                    and (P.require_guard is None or
                         guard(t) does not entail P.require_guard)

Vacuity and applicability checks run at instantiation: an event without
transitions in the model, or a require_guard referencing undeclared names,
marks the property ``vacuous``/``unverifiable`` instead of silently passing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from .ir import Model, PredicateEngine, pred_to_str, pred_vars


@dataclass
class PropertyInstance:
    id: str
    rfc: str
    statement: str
    event: str
    forbid_outputs: List[str]
    require_guard: Optional[Dict[str, Any]] = None
    version_mode: str = "all"
    environment: List[str] = field(default_factory=list)
    event_mapping: Dict[str, Any] = field(default_factory=dict)
    probes: List[Dict[str, Any]] = field(default_factory=list)
    # generative probing (backlog 2.1): {event, base, field_map, zero_fields}
    # - boundary probes are SYNTHESIZED from the excerpt limits, not authored
    synthesis: Dict[str, Any] = field(default_factory=dict)
    status: str = "ready"  # ready | vacuous | unverifiable
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "rfc": self.rfc,
            "statement": self.statement,
            "event": self.event,
            "forbid_outputs": list(self.forbid_outputs),
            "require_guard": self.require_guard,
            "require_guard_str": pred_to_str(self.require_guard) if self.require_guard else "true",
            "version_mode": self.version_mode,
            "environment": list(self.environment),
            "event_mapping": dict(self.event_mapping),
            "probes": list(self.probes),
            "probe_synthesis": dict(self.synthesis),
            "status": self.status,
            "notes": list(self.notes),
        }


class PropertyEngine:
    def __init__(self, properties_yaml: str) -> None:
        with open(properties_yaml, "r", encoding="utf-8") as fh:
            self.raw = yaml.safe_load(fh) or {}
        self.templates = self.raw.get("properties", [])

    def instantiate(self, model: Model, engine: PredicateEngine) -> List[PropertyInstance]:
        out: List[PropertyInstance] = []
        model_events = {t.input_event for t in model.transitions}
        # output vocabulary the checker can actually produce: forbid_outputs
        # are matched against transition outputs, so a name the model can
        # never emit (a typo) makes the property silently unviolable
        vocab = {o for t in model.transitions for o in t.output_events}
        declared_fields: Dict[str, List[str]] = {}
        for fname, decl in model.input_fields.items():
            declared_fields[fname] = [str(e) for e in decl.get("events", [])]
        for raw in self.templates:
            p = PropertyInstance(
                id=raw["id"],
                rfc=raw["rfc"],
                statement=raw.get("statement", ""),
                event=raw["event"],
                forbid_outputs=list(raw.get("forbid_outputs", [])),
                require_guard=raw.get("require_guard"),
                version_mode=raw.get("version_mode", "all"),
                environment=list(raw.get("environment", [])),
                event_mapping=dict(raw.get("event_mapping", {})),
                probes=list(raw.get("probes", [])),
                synthesis=dict(raw.get("probe_synthesis", {}) or {}),
            )
            # applicability / vacuity checks
            if raw["event"] not in model_events and not p.probes and not p.synthesis:
                p.status = "vacuous"
                p.notes.append(f"event {raw['event']} has no transitions in model v{model.version}")
            if p.require_guard is not None:
                unknown = [v for v in pred_vars(p.require_guard, "var") if v not in model.variables]
                unknown += [
                    f for f in pred_vars(p.require_guard, "field")
                    if f not in model.input_fields
                ]
                if unknown:
                    p.status = "unverifiable"
                    p.notes.append(f"require_guard references undeclared names: {unknown}")
            if p.forbid_outputs and vocab:
                dead = [o for o in p.forbid_outputs if o not in vocab]
                if dead:
                    p.notes.append(
                        f"forbid_outputs not producible by the model "
                        f"(typo or unlifted output?): {dead}")
                    if not (set(p.forbid_outputs) & vocab):
                        # the intersection test can never fire: zero
                        # counterexamples and all-compliant probes would be
                        # indistinguishable from genuine conformance
                        p.status = "unverifiable"
                        p.notes.append("no forbid_outputs are producible; property can never fire")
            out.append(p)
        return out
