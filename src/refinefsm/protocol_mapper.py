"""ProtocolMapper (doc 7.1): maps RFC clauses, source locations and model
events.

The mapping is curated in the target config (``events:`` section): each model
event declares how it is lifted from source (a dispatch carrier value, or an
explicit condition string) and which RFC clause justifies it as an abstraction
boundary. The mapper resolves these against the code index, validates that
every declared event actually anchors to source, and exposes the lookup tables
used by the ModelBuilder. Events that cannot be anchored are reported
explicitly (doc stage 2 acceptance: 分析不完整处显式标记).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .code_index import CodeIndex
from .ir import CodeLocation, EvidenceStore, ProtocolEvent


@dataclass
class EventBinding:
    event: ProtocolEvent
    # lifting rule: carrier field + value, or explicit condition string
    carrier_field: str = ""
    carrier_value: Optional[object] = None
    condition: str = ""  # normalized source condition (e.g. "err is not None")
    handler: str = ""  # function that processes this event (if any)
    source_locations: List[CodeLocation] = field(default_factory=list)
    anchored: bool = False  # False = declared but not found in the indexed scope


def _norm_cond(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


class ProtocolMap:
    def __init__(
        self,
        events: List[EventBinding],
        outputs: Dict[str, Tuple[str, bool]],
        phases: List[str],
        initial_phase: str,
        evidence: EvidenceStore,
    ) -> None:
        self.events = events
        self.outputs = outputs  # method name -> (observable event name, observable?)
        self.phases = phases
        self.initial_phase = initial_phase
        self.evidence = evidence
        self.unanchored: List[str] = []

    def by_name(self, name: str) -> Optional[EventBinding]:
        for b in self.events:
            if b.event.name == name:
                return b
        return None

    def event_by_carrier(self, field_name: str, value: object) -> Optional[EventBinding]:
        for b in self.events:
            if b.carrier_field == field_name and b.carrier_value == value:
                return b
        return None

    def event_by_condition(self, condition: str) -> Optional[EventBinding]:
        key = _norm_cond(condition)
        for b in self.events:
            if b.condition and _norm_cond(b.condition) == key:
                return b
        return None


class ProtocolMapper:
    def __init__(self, index: CodeIndex, target, evidence: EvidenceStore) -> None:
        self.index = index
        self.target = target  # TargetConfig
        self.evidence = evidence

    def build(self) -> ProtocolMap:
        bindings: List[EventBinding] = []
        for raw in self.target.event_map:
            ev = ProtocolEvent(
                name=raw["name"],
                direction=raw.get("direction", "in"),
                category=raw.get("category", ""),
                observable=bool(raw.get("observable", True)),
                rfc_clause=raw.get("rfc_clause", ""),
                description=raw.get("description", ""),
            )
            carrier = raw.get("carrier", {}) or {}
            b = EventBinding(
                event=ev,
                carrier_field=carrier.get("var", ""),
                carrier_value=carrier.get("value"),
                condition=_norm_cond(raw.get("condition", "")),
                handler=raw.get("handler", ""),
            )
            bindings.append(b)

        outputs = {
            raw["method"]: (raw["event"], bool(raw.get("observable", True)))
            for raw in self.target.event_map_outputs
        }
        phases = list(self.target.phases)
        pmap = ProtocolMap(
            bindings,
            outputs,
            phases,
            self.target.initial_phase,
            self.evidence,
        )
        self._anchor(bindings)
        pmap.unanchored = [b.event.name for b in bindings if not b.anchored]
        return pmap

    # -- anchoring ------------------------------------------------------------

    def _anchor(self, bindings: List[EventBinding]) -> None:
        """Locate source for each declared event within the indexed scope.

        Anchoring evidence: branch sites in the entry scope whose condition or
        carrier test mentions the event, plus the declared handler function.
        """
        for b in bindings:
            locs: List[CodeLocation] = []
            for fname, info in self.index.functions.items():
                for br in info.branches:
                    if self._branch_matches(b, br.condition):
                        locs.append(
                            CodeLocation(
                                file=info.canon_file,
                                function=fname,
                                line_start=br.line,
                                line_end=br.body_lines[1],
                                node_id=f"{fname}:if{br.line}",
                            )
                        )
            if b.handler and b.handler in self.index.functions:
                info = self.index.functions[b.handler]
                locs.append(
                    CodeLocation(
                        file=info.canon_file,
                        function=info.name,
                        line_start=info.line_start,
                        line_end=info.line_end,
                        node_id=f"{info.name}",
                    )
                )
                b.anchored = True
            if locs:
                b.anchored = True
            b.source_locations = locs
            if locs:
                self.evidence.add(
                    "source",
                    location=f"{locs[0].file}:{locs[0].function}",
                    content=f"event {b.event.name} anchored at "
                    + ", ".join(f"{l.function}:{l.line_start}" for l in locs),
                    event=b.event.name,
                    rfc=b.event.rfc_clause,
                )
        return None

    @staticmethod
    def _branch_matches(b: EventBinding, condition: str) -> bool:
        if b.condition:
            return _norm_cond(condition) == b.condition
        if b.carrier_field:
            # condition mentions the carrier var together with an operator and
            # the carrier value. A STRING value renders into the condition as
            # a quoted literal (repr) - the quotes delimit it already, and a
            # \b before the opening quote never matches (the preceding char
            # is a space, not a word char): string carriers anchored ONLY
            # numerically before target #4 exposed this (surfaced by
            # tlslite-defrag's status carriers; fixed with them)
            cond = _norm_cond(condition)
            if not re.search(rf"\b{re.escape(b.carrier_field)}\b\s*(==|in)\s", cond):
                return False
            rv = repr(b.carrier_value)
            if isinstance(b.carrier_value, str):
                return re.search(re.escape(rv), cond) is not None
            return re.search(rf"\b{re.escape(rv)}\b", cond) is not None
        return False
