"""RefinementManager (doc 7.1 / stage 8): apply validated candidates to the
model, keep immutable snapshots with hashes, dedupe processed counterexamples
and candidates, and enforce the iteration budget.

Termination outputs resolved results plus an explicit unresolved list; a
passing model check is never reported as proof that the real implementation
is safe (doc 6.6 / stage 8).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set, Tuple

from .ir import Model, PredicateEngine, Transition, pred_to_str, stable_hash


def _norm_evidence(rfc_evidence: Any, clause_keys: Optional[Set[str]] = None) -> str:
    """LLM candidates may cite clauses as a string or a list of strings; the
    model IR stores evidence as a list of clause strings, so normalize the
    scalar-or-list contract into one clause string before appending.

    Live models tend to cite a clause as "clause-id: excerpt text". The
    excerpt text is lookup data (rfc_excerpts yaml), not model identity:
    a citation led by a KNOWN clause key canonicalizes to the bare key, so
    the model hash cannot depend on how the model phrased its citation
    (glm-5.1 on the tlslite-ng target appended the paraphrase and the two
    backends stopped converging). Unknown citations pass through verbatim."""
    def _canon(entry: str) -> str:
        entry = entry.strip()
        if clause_keys and ":" in entry:
            head = entry.split(":", 1)[0].strip()
            if head in clause_keys:
                return head
        return entry

    if isinstance(rfc_evidence, (list, tuple)):
        parts = (_canon(str(x)) for x in rfc_evidence)
        return "; ".join(dict.fromkeys(p for p in parts if p))
    return _canon(str(rfc_evidence or ""))


class Refiner:
    def __init__(self, model: Model, max_iterations: int = 5,
                 clause_keys: Optional[Set[str]] = None) -> None:
        self.current = model
        self.snapshots: List[Model] = [model]
        self.changelog: List[Dict[str, Any]] = []
        self.processed: set = set()  # (model_version, cex dedupe key)
        self.ever: set = set()  # dedupe keys processed at any model version
        self.candidate_keys: set = set()  # dedupe of refinement candidates
        self.clause_keys: Set[str] = set(clause_keys or ())
        self.max_iterations = max_iterations
        self.iteration = 0
        self.unresolved: List[Dict[str, Any]] = []

    # -- bookkeeping -----------------------------------------------------------

    def budget_left(self) -> bool:
        return self.iteration < self.max_iterations

    def seen(self, cex_key: str) -> bool:
        return (self.current.version, cex_key) in self.processed

    def ever_seen(self, cex_key: str) -> bool:
        return cex_key in self.ever

    def mark_processed(self, cex_key: str) -> None:
        self.processed.add((self.current.version, cex_key))
        self.ever.add(cex_key)

    def candidate_seen(self, candidate: Dict[str, Any]) -> bool:
        key = json.dumps(candidate, sort_keys=True, default=str)
        h = stable_hash("candidate", key)
        if h in self.candidate_keys:
            return True
        self.candidate_keys.add(h)
        return False

    def record_unresolved(self, item: Dict[str, Any]) -> None:
        self.unresolved.append(item)

    # -- refinements --------------------------------------------------------------

    def apply_guard(self, event: str, guard: Any, rfc_evidence: Any, reason: str) -> Model:
        """Add a spec-required guard to every transition on ``event`` (doc
        6.5: escalation to state refinement). Guards compose conjunctively;
        the model moves to a new immutable version.

        Backlog 3.3: the CONJOINED guard is now checked for satisfiability
        over the declared domains — feasibility ran on the candidate in
        isolation, which said nothing about the carrier guard it lands on.
        A transition whose guard became UNSAT (``phase == CLOSED`` conjoined
        onto a ``phase == HANDSHAKE`` carrier) is marked ``dead-guard``
        instead of silently staying live, and if every transition on the
        event dies the changelog entry records ``dead_event`` (liveness:
        the event can never fire again). The mark is hash-EXCLUDED
        (``validation_status`` is not part of snapshot_hash), so this is
        observability, not identity."""
        rfc_evidence = _norm_evidence(rfc_evidence, self.clause_keys)
        nxt = self.current.clone(self.current.version + 1)
        engine = PredicateEngine(nxt.variables, nxt.input_fields)
        changed: List[str] = []
        dead: List[str] = []
        for t in nxt.transitions:
            if t.input_event != event:
                continue
            t.guard = _conjoin(t.guard, guard)
            t.rfc_evidence = list(dict.fromkeys(t.rfc_evidence + [rfc_evidence]))
            t.validation_status = "unvalidated"
            t.trace_id = f"t-{stable_hash(t.input_event, pred_to_str(t.guard), tuple(t.output_events))[:8]}"
            changed.append(t.trace_id)
            if engine.sat(t.guard) is False:
                t.validation_status = "dead-guard"
                dead.append(t.trace_id)
        nxt.version_hash = nxt.snapshot_hash()
        entry: Dict[str, Any] = {
            "action": "add_guard", "event": event, "guard": pred_to_str(guard),
            "rfc_evidence": rfc_evidence, "reason": reason, "transitions": changed,
            "sat_checked": len(changed), "dead_transitions": dead,
        }
        if dead and len(dead) == len(changed):
            entry["dead_event"] = event
        self._commit(nxt, entry)
        return nxt

    def apply_transition(self, event: str, guard: Any, output_events: List[str],
                         rfc_evidence: Any, reason: str,
                         source_locations: Optional[List[str]] = None) -> Model:
        """Add a new transition (escalated audit finding: the implementation
        has a branch the model did not represent)."""
        rfc_evidence = _norm_evidence(rfc_evidence, self.clause_keys)
        nxt = self.current.clone(self.current.version + 1)
        tr = Transition(
            source_state="*",
            input_event=event,
            guard=guard,
            target_state="*",
            source_locations=source_locations or [],
            variable_updates={},
            output_events=list(output_events),
            rfc_evidence=[rfc_evidence],
            validation_status="unvalidated",
            trace_id="",
        )
        tr.trace_id = f"t-{stable_hash(event, pred_to_str(guard), tuple(output_events), 'esc')[:8]}"
        nxt.transitions.append(tr)
        nxt.version_hash = nxt.snapshot_hash()
        self._commit(nxt, {
            "action": "add_transition", "event": event, "guard": pred_to_str(guard),
            "outputs": output_events, "rfc_evidence": rfc_evidence,
            "reason": reason, "trace_id": tr.trace_id,
        })
        return nxt

    def set_transition_status(self, trace_id: str, status: str) -> None:
        """Mark a transition's validation status on the current model.

        Snapshots stay immutable: the structural hash excludes
        ``validation_status``, so this mark never rewrites a committed
        version hash; it is recorded as a ``mark_status`` changelog entry
        instead (doc stage 8)."""
        for t in self.current.transitions:
            if t.trace_id == trace_id:
                t.validation_status = status
        self.changelog.append({
            "action": "mark_status", "trace_id": trace_id, "status": status,
            "from_version": self.current.version, "to_version": self.current.version,
        })

    def _commit(self, nxt: Model, entry: Dict[str, Any]) -> None:
        entry.update({"from_version": self.current.version, "to_version": nxt.version,
                      "version_hash": nxt.version_hash})
        self.changelog.append(entry)
        self.current = nxt
        self.snapshots.append(nxt)

    def history_summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "version": m.version,
                "hash": m.version_hash,
                "states": len(m.states),
                "transitions": len(m.transitions),
            }
            for m in self.snapshots
        ]


def _conjoin(a: Any, b: Any) -> Any:
    if a is None:
        return b
    if b is None:
        return a
    return {"and": [a, b]}
