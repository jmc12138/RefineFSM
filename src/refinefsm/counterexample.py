"""Counterexample machinery (doc 6.3 / stage 4).

- ModelChecker: explicit-state BFS over the STS/Mealy model with the safety
  property fragment from PropertyEngine; produces counterexamples with the
  full trace (events, pre-states, outputs) mapped to source locations.
- ProbeSpec / probe planning: boundary input cases for events (the test
  generator side of 6.3).
- nuXmv export: emits the model in SMV form for external mature model
  checkers; the built-in BFS keeps the vertical slice self-contained.
"""

from __future__ import annotations

import itertools
import json
from typing import Any, Dict, List, Optional, Tuple

from .ir import Counterexample, Model, PredicateEngine, pred_to_str, pred_vars, stable_hash
from .property_engine import PropertyInstance


class ModelChecker:
    def __init__(
        self,
        model: Model,
        properties: List[PropertyInstance],
        engine: PredicateEngine,
        max_depth: int = 8,
    ) -> None:
        self.model = model
        self.properties = [p for p in properties if p.status == "ready"]
        self.engine = engine
        self.max_depth = max_depth
        self.stats = {"states_explored": 0, "transition_instances": 0,
                      "depth_reached": 0, "domain_truncated_fields": [],
                      "domain_exit_prunes": 0}

    # -- public ---------------------------------------------------------------

    def check(self) -> List[Counterexample]:
        init_vars = {name: decl["initial"] for name, decl in self.model.variables.items()}
        start = (init_vars.get("phase", self.model.initial_state), _freeze(init_vars))
        visited = {start}
        frontier: List[Tuple[str, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]] = [
            (start[0], init_vars, [], [])
        ]
        cexs: List[Counterexample] = []
        seen_violations: set = set()
        depth = 0
        while frontier and depth < self.max_depth:
            next_frontier = []
            for phase, vars_state, path, outputs in frontier:
                self.stats["states_explored"] += 1
                for event, fields in self._event_valuations():
                    for tr in self.model.transitions:
                        if tr.input_event != event:
                            continue
                        env = _env(vars_state, fields)
                        if not _eval_guard(tr.guard, env):
                            continue
                        self.stats["transition_instances"] += 1
                        step_out = list(tr.output_events)
                        new_path = path + [
                            {
                                "event": event,
                                "fields": dict(fields),
                                "outputs": step_out,
                                "guard": pred_to_str(tr.guard),
                                "phase": phase,
                                "vars": dict(vars_state),
                                "trace_id": tr.trace_id,
                                "source_locations": list(tr.source_locations),
                            }
                        ]
                        new_outputs = outputs + step_out
                        for p in self.properties:
                            if p.event != event:
                                continue
                            if not (set(step_out) & set(p.forbid_outputs)):
                                continue
                            if p.require_guard is not None:
                                ent = self.engine.entails(tr.guard, p.require_guard)
                                if ent is True:
                                    continue
                            # the violation key must include the field valuation:
                            # two valuations of the same event sequence are
                            # different traces (reason=short vs reason=over_max)
                            key = (
                                p.id,
                                tuple((e["event"], json.dumps(e["fields"], sort_keys=True))
                                      for e in new_path),
                                _freeze(path[0]["vars"]) if path else _freeze(vars_state),
                            )
                            if key in seen_violations:
                                continue
                            seen_violations.add(key)
                            cexs.append(
                                self._make_cex(p, new_path, new_outputs, tr)
                            )
                        nxt_vars = _apply(self.model, vars_state, tr.variable_updates, fields)
                        if nxt_vars is None:
                            # left declared domain: out of abstraction scope -
                            # counted and disclosed (never silently pruned)
                            self.stats["domain_exit_prunes"] += 1
                            continue
                        nxt_phase = nxt_vars.get("phase", phase)
                        key = (nxt_phase, _freeze(nxt_vars))
                        if key in visited:
                            continue
                        visited.add(key)
                        next_frontier.append((nxt_phase, nxt_vars, new_path, new_outputs))
            frontier = next_frontier
            depth += 1
            self.stats["depth_reached"] = depth
        # keep only the minimal (shortest) counterexample per property AND
        # final-step valuation: longer prefixes reaching the same violating
        # step carry no extra information for triage (classic counterexample
        # minimality), but different field valuations of the final step are
        # genuinely different violations and must not be conflated
        shortest: Dict[Tuple[str, str, str], Counterexample] = {}
        for cex in cexs:
            last = cex.events[-1] if cex.events else {}
            k = (cex.property_id, last.get("event", ""),
                 json.dumps(last.get("fields", {}), sort_keys=True))
            cur = shortest.get(k)
            if cur is None or len(cex.events) < len(cur.events):
                shortest[k] = cex
        return list(shortest.values())

    # -- internals ---------------------------------------------------------------

    def _event_valuations(self) -> List[Tuple[str, Dict[str, Any]]]:
        """Enumerate (event, field valuation) pairs from model.input_fields.
        Carrier fields take the event's own value (value_of); non-carrier
        fields enumerate their domain (bounded)."""
        events = sorted({t.input_event for t in self.model.transitions})
        out: List[Tuple[str, Dict[str, Any]]] = []
        for ev in events:
            field_names = [
                f for f, decl in self.model.input_fields.items() if ev in decl.get("events", [])
            ]
            if not field_names:
                out.append((ev, {}))
                continue
            valuations: List[Dict[str, Any]] = [{}]
            for f in field_names:
                decl = self.model.input_fields[f]
                value_of = decl.get("value_of", {})
                if ev in value_of and value_of[ev] is not None:
                    extra = [{f: value_of[ev]}]
                else:
                    dom = list(decl.get("domain", [])) or [None]
                    if len(dom) > 8:  # cap combinatorial blow-up - disclosed
                        dom = dom[:8]
                        if f not in self.stats["domain_truncated_fields"]:
                            self.stats["domain_truncated_fields"].append(f)
                    extra = [{f: v} for v in dom]
                valuations = [dict(v, **e) for v in valuations for e in extra]
            for fields in valuations:
                out.append((ev, fields))
        return out

    def _make_cex(self, p: PropertyInstance, path: List[Dict[str, Any]], outputs: List[str],
                  tr) -> Counterexample:
        cex = Counterexample(
            id=f"cex-{p.id}-{len(path)}-{stable_hash([(e['event'], e['fields']) for e in path])[:8]}",
            property_id=p.id,
            kind="model-checker",
            events=[{"event": s["event"], "fields": s["fields"]} for s in path],
            path=[{"phase": s["phase"], "vars": s["vars"]} for s in path],
            outputs=outputs,
            source_locations=sorted({loc for s in path for loc in s["source_locations"]}),
            status="open",
            model_version=f"v{self.model.version}+{self.model.version_hash}",
        )
        cex.dedupe()
        return cex


def _freeze(vars_state: Dict[str, Any]) -> Tuple:
    return tuple(sorted((k, str(v)) for k, v in vars_state.items()))


def _env(vars_state: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
    env: Dict[str, Any] = {}
    for k, v in vars_state.items():
        env[f"var:{k}"] = v
    for k, v in fields.items():
        env[f"field:{k}"] = v
    return env


def _eval_guard(guard: Any, env: Dict[str, Any]) -> bool:
    from .ir import eval_pred

    if isinstance(guard, str):
        return True  # opaque guard: over-approximated as enabled
    return eval_pred(guard, env)


def _apply(model: Model, vars_state: Dict[str, Any], updates: Dict[str, Dict[str, Any]],
           fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Apply updates; return None when a value leaves its declared domain
    (explicit abstraction boundary, not silent wrap-around)."""
    new = dict(vars_state)
    for name, upd in (updates or {}).items():
        if "set" in upd:
            val = upd["set"]
        elif "add" in upd:
            val = new.get(name, 0) + upd["add"]
        elif "copy" in upd:
            val = new.get(upd["copy"])
        else:
            continue
        decl = model.variables.get(name)
        if decl is not None:
            dom = decl.get("domain")
            if dom is not None and val not in dom:
                return None
        new[name] = val
    return new


# --------------------------------------------------------------------------
# probes (test-generator side of doc 6.3)
# --------------------------------------------------------------------------


class ProbePlan:
    """Boundary input cases attached to properties (configs/properties.yaml).

    ``audit`` carries the curated audit anchor used when the probe reveals an
    accepted-forbidden case: which function's slice to show the auditor, the
    numeric field/value to compare against the RFC limit, and the model-level
    field/value encoding for the escalation guard.
    """

    def __init__(self, property_id: str, event: str, fields: Dict[str, Any],
                 expect_forbidden: List[str], note: str = "",
                 audit: Optional[Dict[str, Any]] = None) -> None:
        self.property_id = property_id
        self.event = event
        self.fields = fields
        self.expect_forbidden = expect_forbidden
        self.note = note
        self.audit = audit or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "property_id": self.property_id,
            "event": self.event,
            "fields": self.fields,
            "expect_forbidden": self.expect_forbidden,
            "note": self.note,
            "audit": self.audit,
        }


def plan_probes(properties: List[PropertyInstance]) -> List[ProbePlan]:
    plans = []
    for p in properties:
        for probe in p.probes or []:
            plans.append(
                ProbePlan(
                    property_id=p.id,
                    event=p.event,
                    fields=dict(probe.get("fields", {})),
                    expect_forbidden=list(p.forbid_outputs),
                    note=probe.get("note", ""),
                    audit=dict(probe.get("audit", {})),
                )
            )
    return plans


# --------------------------------------------------------------------------
# generative probing (backlog 2.1): probes SYNTHESIZED from machine-readable
# excerpt limits, so the witness shape is machine-found, never authored from
# prior knowledge of the implementation's defect
# --------------------------------------------------------------------------


def _spec_kind(spec: Any) -> str:
    if isinstance(spec, list):
        return "membership"
    if isinstance(spec, dict):
        return next((k for k in ("equals", "max", "min") if k in spec), "?")
    return "max"  # plain integer = maximum (backward-compat demo form)


def _spec_str(spec: Any) -> str:
    return json.dumps(spec) if not isinstance(spec, int) else str(spec)


def _synth_limit_values(spec: Any) -> Tuple[List[Any], List[Any]]:
    """(violating values, conforming controls) derived from ONE limit spec
    alone: adjacent non-conforming and boundary values, generic byte-field
    extremes (0, 255) where they differ, and the limit-exact control for
    max/min specs. Nothing here knows where an implementation deviates."""
    if isinstance(spec, list):
        return [min(spec) - 1, max(spec) + 1, 0, 255], []
    if isinstance(spec, dict):
        if "equals" in spec:
            L = spec["equals"]
            return [L - 1, L + 1, 0, 255], []
        if "max" in spec:
            return [spec["max"] + 1], [spec["max"]]
        if "min" in spec:
            return [spec["min"] - 1], [spec["min"]]
    if isinstance(spec, int):
        return [spec + 1], [spec]
    return [], []


def synthesize_probes(properties: List[PropertyInstance],
                      rfc_excerpts: Dict[str, Any],
                      entry_function: str = "handle_record") -> List[ProbePlan]:
    """Boundary probe plans generated from the excerpt `limits` (doc 6.3 test
    generator): each probe varies ONE field of a conforming base record;
    violating values carry the property's forbid list, conforming controls
    carry none (an accepted control is compliant behavior, not a hit). The
    audit anchor is derived from the probe itself - the numeric limit field
    and value for the deterministic comparison, the model-level field/value
    pair the escalation guard encodes. ``entry_function`` names the analyzed
    entry the audit anchor resolves against (the target config's
    entry_function; the 2.1-era hardcode of "handle_record" is what broke
    anchoring for every later probe target)."""
    plans: List[ProbePlan] = []
    for p in properties:
        syn = p.synthesis or {}
        event = syn.get("event", "")
        base = dict(syn.get("base") or {})
        if not event or not base:
            continue
        limits = (rfc_excerpts.get(p.rfc) or {}).get("limits") or {}
        seen: set = set()
        for limit_key, field in (syn.get("field_map") or {}).items():
            spec = limits.get(limit_key)
            if spec is None:
                continue
            violating, controls = _synth_limit_values(spec)
            for v, forbid in ([(x, True) for x in violating]
                              + [(x, False) for x in controls]):
                if (field, v) in seen:
                    continue
                seen.add((field, v))
                kind = _spec_kind(spec)
                note = (f"synthesized probe ({kind} limit {limit_key}="
                        f"{_spec_str(spec)}): {field}={v}"
                        + ("" if forbid else " [conforming control]"))
                plans.append(ProbePlan(
                    property_id=p.id,
                    event=event,
                    fields={**base, field: v},
                    expect_forbidden=list(p.forbid_outputs) if forbid else [],
                    note=note,
                    audit={
                        "function": entry_function,
                        "field": limit_key,
                        "value": v,
                        "model_field": "" if field == "truncate" else field,
                        "model_value": v,
                    },
                ))
        # generic minimal shapes the limits never name: a zero-valued field
        for f in (syn.get("zero_fields") or []):
            if (f, 0) in seen or not base.get(f):
                continue
            seen.add((f, 0))
            plans.append(ProbePlan(
                property_id=p.id,
                event=event,
                fields={**base, f: 0},
                expect_forbidden=[],
                note=f"synthesized probe (generic zero shape): {f}=0",
                audit={"function": entry_function, "field": f, "value": 0,
                       "model_field": f, "model_value": 0},
            ))
    return plans


# --------------------------------------------------------------------------
# nuXmv export (stage 3: 供 nuXmv 或其他成熟模型检查器使用)
# --------------------------------------------------------------------------


def export_nuxmv(model: Model) -> str:
    """Render the model as an SMV module.

    This is an export utility for external model checkers; the built-in BFS
    checker above is what the vertical slice executes. Boolean/int/enum
    variables are emitted, and every input field referenced by any guard is
    declared (as ``input_<field>``) so guards reference declared symbols.
    Each input event gets ONE disjunctive TRANS -
    ``(input_event = X) -> ((g1 & u1) | (g2 & u2) | ...)`` - so overlapping
    same-event guards are a nondeterministic choice (union of successors,
    what the checker computes), never a deadlock (conjoined TRANS intersect
    disagreeing successors) or a silent shadow (first-match ``case`` arm).
    Opaque string guards are dropped with a comment (over-approximations,
    see builder). ``copy`` updates are emitted as next(var) = source.
    """
    lines: List[str] = ["MODULE main"]
    lines.append("  VAR")
    for name, decl in model.variables.items():
        lines.append(f"    {name} : {_smv_type(decl)};")
    events = sorted({t.input_event for t in model.transitions})
    lines.append("    input_event : {" + ", ".join(events) + "};")
    # every field any guard references must be a declared symbol; fields are
    # unconstrained VARs (nondeterministic per step), like input_event
    refd_fields = sorted({f for t in model.transitions for f in _guard_fields(t.guard)})
    guard_values: Dict[str, list] = {}
    for t in model.transitions:
        for p in _guard_value_preds(t.guard):
            guard_values.setdefault(p["field"], []).append(p.get("value"))
    for fname in refd_fields:
        decl = model.input_fields.get(fname, {})
        lines.append(f"    input_{fname} : "
                     f"{_smv_field_type(decl, guard_values.get(fname, []))};")
    lines.append("  ASSIGN")
    lines.append(f"    init(phase) := {model.initial_state};")
    for name, decl in model.variables.items():
        if name == "phase":
            continue
        init = _smv_val(decl["initial"])
        lines.append(f"    init({name}) := {init};")
    # per-event disjunctive TRANS: same-event transitions with overlapping
    # guards are a nondeterministic CHOICE (union of per-transition
    # successors), which is what the BFS checker computes; one conjoined
    # TRANS per transition would INTERSECT disagreeing successors (an
    # overlapping-guard overlap becomes a deadlock) and a ``case`` arm would
    # shadow all but the first match. Guards failing for a valuation make the
    # consequent false (no successor) - matching the checker, which enqueues
    # nothing for a non-firing (event, valuation) pair
    by_event: Dict[str, List[Any]] = {}
    for t in model.transitions:
        by_event.setdefault(t.input_event, []).append(t)
    for event in sorted(by_event):
        disjuncts: List[str] = []
        for t in by_event[event]:
            guard = _smv_pred(t.guard)
            nxt: List[str] = []
            for var, upd in t.variable_updates.items():
                if "set" in upd:
                    nxt.append(f"next({var}) = {_smv_val(upd['set'])}")
                elif "add" in upd:
                    nxt.append(f"next({var}) = {var} + {upd['add']}")
                elif "copy" in upd:
                    nxt.append(f"next({var}) = {upd['copy']}")
            if t.target_state != "*":
                nxt.append(f"next(phase) = {t.target_state}")
            if not nxt:
                nxt = [f"next(phase) = phase"]  # self-loop default, per disjunct
            disjuncts.append(f"({guard} & {' & '.join(nxt)})")
        lines.append("  TRANS")
        lines.append(f"    (input_event = {event}) -> ({' | '.join(disjuncts)})")
    text = "\n".join(lines) + "\n"
    return text


def _guard_fields(guard: Any) -> List[str]:
    """Input fields referenced by a structured guard (opaque strings
    over-approximate and contribute nothing declarable)."""
    if guard is None or isinstance(guard, str):
        return []
    return pred_vars(guard, "field")


def _guard_value_preds(guard: Any) -> List[Dict[str, Any]]:
    """Structured guard atoms that compare an input field to a literal
    ({field, op, value}); recurses through and/or/not combinators (target #5:
    the leaked ``not kind == "alert"`` branch guards are where the undeclared
    enum value lived) and opaque string guards contribute none."""
    if guard is None or isinstance(guard, str):
        return []
    if isinstance(guard, list):
        out: List[Dict[str, Any]] = []
        for sub in guard:
            out.extend(_guard_value_preds(sub))
        return out
    if "and" in guard or "or" in guard:
        out = []
        for sub in guard.get("and") or guard.get("or"):
            out.extend(_guard_value_preds(sub))
        return out
    if "not" in guard:
        return _guard_value_preds(guard["not"])
    if guard.get("field") is not None:
        return [guard]
    return []


def _smv_type(decl: Dict[str, Any]) -> str:
    if decl["type"] == "bool":
        return "boolean"
    if decl["type"] == "int":
        dom = [v for v in decl.get("domain", [0]) if isinstance(v, int)]
        lo, hi = (min(dom), max(dom)) if dom else (0, 0)
        return f"{lo}..{hi}"
    vals = ", ".join(str(v) for v in decl.get("domain", []))
    return f"{{{vals}}}"


def _smv_field_type(decl: Dict[str, Any], guard_values: List[Any]) -> str:
    """Input-field declarations carry domains, not always a type; infer the
    SMV type the same way the predicate engine does (bool -> boolean, str
    enum -> {..}, int -> range). A field with NO domain (e.g. an escalation
    guard referenced it before any event declared it) is typed from its guard
    comparison values: ints get a wide range (an inequality guard must not
    restrict a nondeterministic input), strings an enum of the observed
    values - the old silent boolean default was ill-typed for int guards."""
    dom = list(decl.get("domain", []) or [])
    if dom and all(isinstance(v, bool) for v in dom):
        return "boolean"
    if dom and all(isinstance(v, str) for v in dom):
        # guard-referenced values OUTSIDE the declared enum must still be
        # declared symbols: a negated branch guard can name a carrier value
        # no event carries (target #5: kind != "alert" leaks into every
        # later branch while only adesc-carrier events anchor alerts), and
        # an undeclared enum literal is an SMV PARSE error, not a semantic
        # over-approximation. Union the domain with the referenced values.
        extra = sorted({v for v in guard_values
                        if isinstance(v, str) and v not in dom})
        return "{" + ", ".join(dom + extra) + "}"
    ints = [v for v in dom if isinstance(v, int)]
    if ints:
        return f"{min(ints)}..{max(ints)}"
    vals = [v for v in guard_values if v is not None]
    if vals and all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        return "0..4294967295"
    if vals and all(isinstance(v, str) for v in vals):
        return "{" + ", ".join(sorted(set(vals))) + "}"
    return "boolean"  # nothing known: weakest default


def _smv_val(v: Any) -> str:
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    return str(v)


def _smv_pred(pred: Any) -> str:
    if pred is None:
        return "TRUE"
    if isinstance(pred, str):
        return "TRUE"
    if "not" in pred:
        if isinstance(pred["not"], str):
            # a negated OPAQUE guard is dropped exactly like the opaque atom:
            # it imposes nothing. Rendering it as !(TRUE) = FALSE would make
            # every guard stacked after an unparsable branch dead in the
            # export while the internal checker over-approximates it to
            # firing (target #5: the flat dispatch's kind != "" branch)
            return "TRUE"
        return f"!({_smv_pred(pred['not'])})"
    if "and" in pred:
        return "(" + " & ".join(_smv_pred(x) for x in pred["and"]) + ")"
    if "or" in pred:
        return "(" + " | ".join(_smv_pred(x) for x in pred["or"]) + ")"
    name = pred.get("var") or ("input_" + pred.get("field", ""))
    op = {"==": "=", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">=", "in": "in"}[pred["op"]]
    val = _smv_val(pred["value"])
    if pred["op"] == "in":
        vals = ", ".join(_smv_val(v) for v in pred["value"])
        return f"{name} in {{{vals}}}"
    if isinstance(pred["value"], str) and not pred.get("var"):
        val = val  # enum value
    return f"{name} {op} {val}"
