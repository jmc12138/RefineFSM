"""ModelBuilder (doc 7.1 / stage 3): build the initial conservative
control-location STS/extended-Mealy model.

Rules implemented here follow doc 6.1 and stage 3 exactly:

- keep protocol phase boundaries and the main cross-function calls;
- merge internal sequencing nodes that do not change protocol observations;
- never create a state from a single return code or log line;
- differences whose equivalence is uncertain stay as audit candidates (the
  builder only lifts what the code index can see; guards it cannot normalize
  are kept as opaque (over-approximating, always-true) predicates and marked).

States are protocol phase values; persistent variables ride along in the
model-checker's state. Transitions derive from dispatch branches lifted by the
ProtocolMapper's event bindings, with guards from enclosing persistent
conditions and updates from literal-valued variable writes.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .code_index import BranchSite, CodeIndex, FunctionInfo
from .ir import (
    EvidenceStore,
    Model,
    ModelState,
    Transition,
    pred_to_str,
    stable_hash,
)
from .protocol_mapper import ProtocolMap

# backlog 3.3: int-domain derivation bounds. A pure counter (no comparison
# evidence) gets a window around its initial; wider evidence truncates to the
# CAP values nearest the initial, always disclosed in a build note.
_INT_COUNTER_WINDOW = 8
_INT_DOMAIN_CAP = 16


def _derive_int_domain(name: str, initial: int, bounds: List[Tuple[str, int]],
                       steps: List[int]) -> Tuple[List[int], str]:
    """Evidence-based int domain (backlog 3.3): contiguous [lo..hi] from the
    initial plus comparison bounds, widened by the counter window (initial ±
    step*WINDOW) when the code increments the variable. Wider spans truncate
    to the CAP values nearest the initial with a disclosure note. With no
    evidence at all the synthetic placeholder domain survives (note kept
    honest about why)."""
    if not bounds and not steps:
        domain = [-1, 0, 1, 2, 3, 1000]
        note = (f"variable {name}: synthetic int domain [-1,0,1,2,3,1000] "
                f"(placeholder; no comparison bounds or increments found in "
                f"the indexed source - a counter/sequence number prunes "
                f"exploration past 3)")
        return domain, note
    lows = [v for op, v in bounds if op in ("Gt", "GtE")]
    highs = [v for op, v in bounds if op in ("Lt", "LtE")]
    eqs = [v for op, v in bounds if op == "Eq"]
    lo = min([initial] + lows + eqs)
    hi = max([initial] + highs + eqs)
    parts = []
    if bounds:
        parts.append(f"comparison bounds {sorted(set(bounds))!r}")
    if steps:
        w = _INT_COUNTER_WINDOW
        lo = min(lo, initial + min(steps) * w)
        hi = max(hi, initial + max(steps) * w)
        parts.append(f"counter window initial±{w}*step")
    domain = list(range(lo, hi + 1))
    trunc = ""
    if len(domain) > _INT_DOMAIN_CAP:
        domain = sorted(
            sorted(domain, key=lambda v: (abs(v - initial), v))[:_INT_DOMAIN_CAP])
        trunc = (f"; span [{lo}..{hi}] truncated to the {_INT_DOMAIN_CAP} "
                 f"values nearest the initial {initial} (checker enumeration "
                 f"bound, disclosed - far bound values are dropped)")
    note = (f"variable {name}: int domain [{domain[0]}..{domain[-1]}] derived "
            f"from code evidence ({'; '.join(parts)}){trunc}")
    return domain, note


def _literal(text: str) -> Any:
    text = text.strip()
    if text in ("True", "False"):
        return text == "True"
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    return text


_CARRIER_RE = r"(-?\d+|'[^']*'|\"[^\"]*\"|True|False|\([^()]*\))"

# plain or dotted name (backlog 3.1): attribute carriers and guards render as
# ``header.type`` / ``sock.version`` after _render strips ``self.``
_NAME_RE = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"


def normalize_condition(
    cond: str, input_field_vars: Dict[str, str], var_names: set
) -> List[Dict[str, Any]]:
    """Normalize one rendered condition into a list of atomic predicates.

    Returns [] for conditions that carry no guard information the builder can
    understand (the caller decides what an empty list means: event trigger vs
    opaque guard). Unknown constructs become opaque string guards upstream.
    """
    c = re.sub(r"\s+", " ", cond.strip())
    out: List[Dict[str, Any]] = []
    # split conjunctions rendered by ast.unparse
    conjuncts = [p.strip() for p in re.split(r"\band\b", c)] if " and " in c else [c]
    for part in conjuncts:
        # field/carrier test: ctype == 8 / msg_type == 2 / ctype in (8, 1)
        for local, field_name in input_field_vars.items():
            m = re.fullmatch(rf"{re.escape(local)}\s*==\s*{_CARRIER_RE}", part)
            if m:
                val = _literal(m.group(1))
                out.append({"field": field_name, "op": "==", "value": val})
                break
            m = re.fullmatch(rf"{re.escape(local)}\s+in\s+\(([^()]*)\)", part)
            if m:
                vals = [_literal(x) for x in m.group(1).split(",") if x.strip()]
                out.append({"field": field_name, "op": "in", "value": vals})
                break
        else:
            m = re.fullmatch(rf"({_NAME_RE})\s*(==|!=|<=|>=|<|>)\s*{_CARRIER_RE}", part)
            if m and m.group(1) in var_names:
                out.append({"var": m.group(1), "op": m.group(2), "value": _literal(m.group(3))})
                continue
            if re.fullmatch(_NAME_RE, part) and part in var_names:
                out.append({"var": part, "op": "==", "value": True})
                continue
            m = re.fullmatch(rf"(?:not|!)\s*\(?\s*({_NAME_RE})\s*\)?", part)
            if m and m.group(1) in var_names:
                out.append({"var": m.group(1), "op": "==", "value": False})
                continue
            # unparse renders "not x" without parens; also "!(x == 1)" forms
            m = re.fullmatch(r"!\s*\((.+)\)", part)
            if m:
                sub = normalize_condition(m.group(1), input_field_vars, var_names)
                for s in sub:
                    out.append({"not": s})
                continue
            m = re.fullmatch(rf"({_NAME_RE})\s+is\s+not\s+None", part)
            if m:
                continue  # event-trigger style condition, not a guard
            # opaque: keep as string predicate (always-true over-approximation)
            out.append(part)
    return out


class BuildNote:
    """Explicit record of analysis incompleteness (doc stage 2 acceptance)."""

    def __init__(self) -> None:
        self.notes: List[str] = []

    def add(self, msg: str) -> None:
        self.notes.append(msg)


class ModelBuilder:
    def __init__(
        self,
        index: CodeIndex,
        pmap: ProtocolMap,
        target,
        evidence: EvidenceStore,
    ) -> None:
        self.index = index
        self.pmap = pmap
        self.target = target  # TargetConfig
        self.evidence = evidence
        self.notes = BuildNote()

    # -- public ---------------------------------------------------------------

    def build(self) -> Model:
        variables = self._derive_variables()
        var_names = set(variables.keys())
        transitions: List[Transition] = []
        entry = self.index.functions.get(self.target.entry_function)
        if entry is None:
            raise RuntimeError(f"entry function {self.target.entry_function} not indexed")
        for br in entry.branches:
            transitions.extend(self._lift_branch(entry, br, var_names, inherited_event=None))
        # Note: nested second-level dispatch inside a handler (handler has its
        # own carrier dispatch) is an explicit scope limit of this prototype:
        # it is reported as a build note rather than mis-lifted.
        for fname in self.index.entry_scope(self.target.entry_function, self.target.scope_depth):
            fn = self.index.functions.get(fname)
            if fn is None:
                continue
            if fname != self.target.entry_function and any(
                b.dispatch_var in self.target.input_field_vars for b in fn.branches
            ):
                self.notes.add(
                    f"{fname}: nested input dispatch inside handler is outside the "
                    f"prototype lifting scope; its branches are not lifted"
                )
            if fn.loop_branch_lines:
                self.notes.add(
                    f"{fname}: branches inside loop bodies (lines "
                    f"{','.join(str(l) for l in fn.loop_branch_lines)}) are lifted "
                    f"with the loop condition outside the guard stack "
                    f"(over-approximation)"
                )
        transitions = self._dedupe(transitions)

        model = Model(
            version=0,
            parent_version=None,
            initial_state=self.target.initial_phase,
            variables=variables,
            input_fields=self._derive_input_fields(),
            states=[
                ModelState(
                    id=phase,
                    protocol_phase=phase,
                    control_locations=[],
                    persistent_predicates=[],
                    evidence=[],
                    abstraction_version=0,
                )
                for phase in self.pmap.phases
            ],
            transitions=transitions,
        )
        # attach phase anchors as control locations
        for st in model.states:
            for fn_name in self.target.phase_anchors.get(st.id, []):
                info = self.index.functions.get(fn_name)
                if info is not None:
                    from .ir import CodeLocation

                    st.control_locations.append(
                        CodeLocation(file=info.canon_file, function=info.name,
                                     line_start=info.line_start, line_end=info.line_end,
                                     node_id=info.name)
                    )
        model.version_hash = model.snapshot_hash()
        return model

    # -- variables --------------------------------------------------------------

    def _derive_variables(self) -> Dict[str, Dict[str, Any]]:
        """Persistent variables: written anywhere in the entry scope (they live
        across messages because handlers run per message); types from the
        ``__init__`` literal initializers when available."""
        writes: Dict[str, List[str]] = {}
        reads: Dict[str, List[str]] = {}
        for fname, info in self.index.functions.items():
            for w in info.var_writes:
                writes.setdefault(w, []).append(fname)
            for r in info.var_reads:
                reads.setdefault(r, []).append(fname)
        init = self.index.functions.get("__init__")
        inits: Dict[str, Any] = {}
        if init is not None:
            inits = dict(init.constants)
        variables: Dict[str, Dict[str, Any]] = {}
        declared_phases = self.pmap.phases
        excludes = set(self.target.variable_excludes or [])
        # which variables are per-key abstractions (backlog 3.2): subscript
        # stores abstract a whole buffer to one variable - disclosed, never
        # silently approximated
        sub_writers: Dict[str, List[str]] = {}
        for fname, info in self.index.functions.items():
            for w in getattr(info, "subscript_writes", []) or []:
                sub_writers.setdefault(w, []).append(fname)
        # int-domain evidence (backlog 3.3): comparison literals and counter
        # steps, gathered per name across the entry scope
        int_bounds: Dict[str, List[Tuple[str, int]]] = {}
        int_step_map: Dict[str, List[int]] = {}
        for info in self.index.functions.values():
            for nm, op, val in getattr(info, "compare_bounds", []) or []:
                if isinstance(val, int) and not isinstance(val, bool):
                    int_bounds.setdefault(nm, []).append((op, val))
            for nm, vs in (getattr(info, "int_steps", None) or {}).items():
                int_step_map.setdefault(nm, []).extend(vs)
        for name, fns in writes.items():
            if "." in name and set(fns) == {"__init__"}:
                # dotted store recognized since 3.1/3.2 (e.g. the tlslite
                # harness's ``self._rl.version = (3, 3)`` setup line): an
                # attribute written ONLY at construction is initialization,
                # not cross-message protocol state - kept out of the model,
                # disclosed (plain ``self.X = lit`` keeps its legacy
                # semantics unchanged)
                self.notes.add(
                    f"variable {name}: dotted attribute written only in "
                    f"__init__ (initialization); not lifted to a model variable")
                continue
            if name in excludes:
                # adapter resource handles (transport, wrapped real object):
                # written in __init__, never protocol state - kept out of the
                # model BY CONFIG, disclosed as a build note (never silent)
                self.notes.add(
                    f"variable {name}: excluded by variables.exclude "
                    f"(resource handle, not protocol state; written by "
                    f"{','.join(sorted(set(fns)))})")
                continue
            decl: Dict[str, Any] = {}
            init_val = inits.get(name)
            if isinstance(init_val, bool):
                decl = {"type": "bool", "initial": init_val, "domain": [True, False]}
            elif isinstance(init_val, int):
                domain, note = _derive_int_domain(
                    name, init_val, int_bounds.get(name, []), int_step_map.get(name, []))
                decl = {"type": "int", "initial": init_val, "domain": domain}
                self.notes.add(note)
            elif isinstance(init_val, str):
                decl = {"type": "string", "initial": init_val,
                        "domain": declared_phases if init_val in declared_phases else [init_val]}
            elif name in inits and init_val is None:
                decl = {"type": "unset", "initial": None, "domain": [None]}
                self.notes.add(
                    f"variable {name}: initialized to None in __init__ "
                    f"(handle or unset slot); modeled as a single unset "
                    f"variable, its later object state not modeled")
            elif name in inits and isinstance(init_val, (dict, list, set, frozenset,
                                                         tuple, bytearray, bytes)):
                decl = {"type": "container", "initial": "empty",
                        "domain": ["empty", "nonempty"]}
                self.notes.add(
                    f"variable {name}: container initializer {init_val!r} "
                    f"modeled as an abstract empty/nonempty buffer; per-key "
                    f"and per-element state not modeled")
            else:
                if name in (self.target.variable_decls or {}):
                    # 3.2 write-site breadth can FIND a variable whose store
                    # has no foldable literal (self.session.state = ...) - the
                    # explicit config declaration is stronger intent than the
                    # derived placeholder, so declare wins, disclosed
                    decl = dict(self.target.variable_decls[name])
                    self.notes.add(
                        f"variable {name}: write site recognized but no literal "
                        f"initializer; variables.declare overrides the derived "
                        f"placeholder (written by {','.join(sorted(set(fns)))})")
                else:
                    self.notes.add(f"variable {name}: initial value not a literal in __init__; "
                                   f"declared without initial (written by {','.join(sorted(set(fns)))})")
                    decl = {"type": "int", "initial": 0, "domain": [0, 1, 2, 3, 1000]}
            if name in sub_writers:
                self.notes.add(
                    f"variable {name}: written by subscript store(s) in "
                    f"{','.join(sorted(set(sub_writers[name])))} - abstracted "
                    f"to the single variable, per-key/per-message state not "
                    f"modeled (backlog 3.2)")
            variables[name] = decl
        # config-declared variables (backlog 3.1): dotted persistent
        # attributes (``sock.version``) are read in guard conditions but
        # never written by a recognized ``self.X = literal`` store, so there
        # is no writes-site to derive them from - the config declares them
        for name, decl in (self.target.variable_decls or {}).items():
            if name in excludes:
                self.notes.add(
                    f"variable {name}: declared by variables.declare but also "
                    f"excluded by variables.exclude; exclude wins")
                continue
            if name in variables:
                continue
            variables[name] = dict(decl)
            self.notes.add(f"variable {name}: declared by variables.declare (config)")
        # phase variable: declared from config phases when handlers write it
        if "phase" not in variables and self.pmap.phases:
            variables["phase"] = {"type": "string", "initial": self.pmap.initial_phase,
                                  "domain": declared_phases}
        if "phase" in variables:
            variables["phase"]["domain"] = declared_phases or variables["phase"]["domain"]
        return variables

    # -- transitions --------------------------------------------------------------

    def _lift_branch(self, fn: FunctionInfo, br: BranchSite, var_names: set,
                     inherited_event: Optional[str], handler_call: bool = False) -> List[Transition]:
        events = self._resolve_events(br, inherited_event)
        if not events:
            if br.condition and not br.enclosing:
                self.notes.add(
                    f"{fn.name}:{br.line}: branch '{br.condition}' could not be lifted to an event "
                    f"(no carrier/config match); kept out of the initial model"
                )
            return []
        guards = self._branch_guards(br, var_names)
        # the direct (fallthrough) statements of the branch run only when the
        # nested swallowing ifs did not fire: add their negated conditions
        for cond in br.direct_guard_conds:
            for pred in normalize_condition(cond, self.target.input_field_vars, var_names):
                if pred not in guards:
                    guards.append(pred)
        if br.fallthrough_uncertain:
            self.notes.add(
                f"{fn.name}:{br.line}: nested branch does not swallow all paths; "
                f"the fallthrough transition is an over-approximation"
            )
        outputs, updates, locations = self._branch_effect(fn, br)
        if not outputs and not updates and not br.direct_calls:
            # pure dispatch container (its nested branches carry the effects)
            return []
        guard_pred = self._and(guards)
        out: List[Transition] = []
        for event, event_rfc in events:
            tr = Transition(
                source_state="*",
                input_event=event,
                guard=guard_pred if guard_pred else None,
                target_state="*",
                source_locations=locations,
                variable_updates=dict(updates),
                output_events=outputs,
                rfc_evidence=[event_rfc] if event_rfc else [],
                validation_status="initial",
                trace_id="",
            )
            tr.trace_id = f"t-{stable_hash(event, pred_to_str(tr.guard), tuple(outputs), fn.name, br.line)[:8]}"
            self.evidence.add(
                "source",
                location=locations[0] if locations else fn.canon_file,
                content=f"transition {event} [{pred_to_str(tr.guard)}] -> {outputs} from branch "
                        f"{fn.name}:{br.line}",
            )
            if event_rfc:
                self.evidence.add("rfc", location=event_rfc, content=f"abstraction boundary for event {event}")
            out.append(tr)
            # handler-call expansion: a dispatch branch whose direct body only
            # calls one handler with no dispatch of its own -> merge facts
            if not handler_call:
                out.extend(self._expand_handler_call(fn, br, var_names, tr))
        return out

    def _expand_handler_call(self, fn: FunctionInfo, br: BranchSite, var_names: set,
                             parent: Transition) -> List[Transition]:
        handlers = [
            c.split(".", 1)[1] for c in br.direct_calls
            if c.startswith("self.") and c.split(".", 1)[1] in self.index.functions
        ]
        merged: List[Transition] = []
        for h in handlers:
            hinfo = self.index.functions[h]
            has_own_dispatch = any(
                b.dispatch_var in self.target.input_field_vars for b in hinfo.branches
            )
            if has_own_dispatch:
                continue  # nested dispatch: lifted separately with inherited guards
            if len(hinfo.branches) > 0:
                # handler with guard branches but no dispatch: lift each as a
                # specialization of the parent transition
                for hbr in hinfo.branches:
                    guards = self._branch_guards(hbr, var_names) + self._branch_guards(br, var_names)
                    outputs, updates, locations = self._branch_effect(hinfo, hbr)
                    if not outputs and not updates:
                        continue
                    guard_pred = self._and(guards)
                    tr = Transition(
                        source_state="*",
                        input_event=parent.input_event,
                        guard=guard_pred if guard_pred else None,
                        target_state="*",
                        source_locations=parent.source_locations + locations,
                        variable_updates=updates,
                        output_events=outputs,
                        rfc_evidence=list(parent.rfc_evidence),
                        validation_status="initial",
                        trace_id="",
                    )
                    tr.trace_id = f"t-{stable_hash(tr.input_event, pred_to_str(tr.guard), tuple(outputs), h, hbr.line)[:8]}"
                    merged.append(tr)
                if merged:
                    return merged
            # plain handler: merge its direct facts into the parent transition
            outputs, updates, _ = self._branch_effect(hinfo, None)
            if outputs or updates:
                parent.output_events = sorted(set(parent.output_events) | set(outputs))
                for var, upd in updates.items():
                    if var not in parent.variable_updates:
                        parent.variable_updates[var] = upd
                parent.source_locations = parent.source_locations + [
                    f"{hinfo.canon_file}:{h}:{hinfo.line_start}"
                ]
        return merged

    # -- helpers ------------------------------------------------------------------

    def _resolve_events(self, br: BranchSite, inherited_event: Optional[str]) -> List[Tuple[str, str]]:
        """Resolve the branch to one or more (event name, rfc) pairs.
        Carrier ``in``-tests expand to one transition per bound event."""
        # 1. explicit condition binding (e.g. InvalidRecord / "err is not None")
        for b in self.pmap.events:
            if b.condition and re.sub(r"\s+", " ", b.condition) == re.sub(r"\s+", " ", br.condition):
                return [(b.event.name, b.event.rfc_clause)]
        conjuncts = re.split(r"\band\b", br.condition) if " and " in br.condition else [br.condition]
        # 2. own condition carries a carrier test
        for part in conjuncts:
            for local, field_name in self.target.input_field_vars.items():
                m = re.fullmatch(rf"\s*{re.escape(local)}\s*==\s*{_CARRIER_RE}\s*", part.strip())
                if m:
                    val = _literal(m.group(1))
                    binding = self.pmap.event_by_carrier(field_name, val)
                    if binding:
                        return [(binding.event.name, binding.event.rfc_clause)]
                    return []
                m = re.fullmatch(rf"\s*{re.escape(local)}\s+in\s+\(([^()]*)\)\s*", part.strip())
                if m:
                    vals = [_literal(x) for x in m.group(1).split(",") if x.strip()]
                    pairs = []
                    for v in vals:
                        b = self.pmap.event_by_carrier(field_name, v)
                        if b is None:
                            self.notes.add(
                                f"{br.line}: carrier value {v!r} has no configured event; skipped"
                            )
                        else:
                            pairs.append((b.event.name, b.event.rfc_clause))
                    return pairs
        # 3. inherited from an enclosing carrier condition (nested guard branch)
        if inherited_event:
            return [(inherited_event, "")]
        for enc in reversed(br.enclosing):
            for part in re.split(r"\band\b", enc):
                for local, field_name in self.target.input_field_vars.items():
                    m = re.fullmatch(rf"\s*{re.escape(local)}\s*==\s*{_CARRIER_RE}\s*", part.strip())
                    if m:
                        binding = self.pmap.event_by_carrier(field_name, _literal(m.group(1)))
                        if binding:
                            return [(binding.event.name, binding.event.rfc_clause)]
        return []

    def _branch_guards(self, br: BranchSite, var_names: set) -> List[Any]:
        guards: List[Any] = []
        # enclosing conditions: keep persistent/phase guards, drop carrier tests
        for enc in br.enclosing:
            for pred in normalize_condition(enc, self.target.input_field_vars, var_names):
                if "field" in pred:
                    continue
                if pred not in guards:
                    guards.append(pred)
        # own condition: non-carrier conjuncts become guards (e.g. phase check
        # inside a message branch); carrier conjuncts define the event
        conjuncts = re.split(r"\band\b", br.condition) if " and " in br.condition else [br.condition]
        carrier_vars = set(self.target.input_field_vars.keys())
        for part in conjuncts:
            mentions_carrier = any(re.search(rf"\b{re.escape(cv)}\b", part) for cv in carrier_vars)
            if mentions_carrier:
                continue
            for pred in normalize_condition(part, self.target.input_field_vars, var_names):
                if pred not in guards:
                    guards.append(pred)
        # opaque string guards: mark in notes (over-approximation); iterate a
        # copy - removing from `guards` while iterating it skips consecutive
        # opaque guards and loses their notes
        for g in [x for x in guards if isinstance(x, str)]:
            self.notes.add(
                f"{br.line}: guard '{g}' not normalized; kept as opaque (always-true) predicate"
            )
            guards.remove(g)
        return guards

    def _branch_effect(self, fn: FunctionInfo, br: Optional[BranchSite]) -> Tuple[List[str], Dict[str, Dict[str, Any]], List[str]]:
        outputs: List[str] = []
        updates: Dict[str, Dict[str, Any]] = {}
        locations: List[str] = []
        if br is None:
            # whole-function summary for plain handlers
            for m in fn.calls:
                if m.startswith("self.") and m.split(".", 1)[1] in self.pmap.outputs:
                    outputs.append(self.pmap.outputs[m.split(".", 1)[1]][0])
            for var, kind, val in fn.direct_updates:
                updates.setdefault(var, {kind: val})
            locations = [f"{fn.canon_file}:{fn.name}:{fn.line_start}"]
            return sorted(set(outputs)), updates, locations
        for m in br.direct_outputs:
            if m in self.pmap.outputs:
                ev_name, observable = self.pmap.outputs[m]
                if observable:
                    outputs.append(ev_name)
        for var, kind, val in br.updates:
            if var not in updates:
                updates[var] = {kind: val}
        locations = [f"{fn.canon_file}:{fn.name}:{br.line}"]
        return sorted(set(outputs)), updates, locations

    def _derive_input_fields(self) -> Dict[str, Dict[str, Any]]:
        """field -> {domain, events, value_of} where value_of maps a carrier
        event to its field value (used by the checker's input enumeration)."""
        fields: Dict[str, Dict[str, Any]] = {}
        for b in self.pmap.events:
            if b.carrier_field:
                entry = fields.setdefault(b.carrier_field, {"domain": [], "events": [], "value_of": {}})
                if b.carrier_value is not None and b.carrier_value not in entry["domain"]:
                    entry["domain"].append(b.carrier_value)
                if b.event.name not in entry["events"]:
                    entry["events"].append(b.event.name)
                entry["value_of"][b.event.name] = b.carrier_value
        # declared non-carrier fields (e.g. InvalidRecord.reason for probes)
        for raw in self.target.event_map:
            for fname, dom in (raw.get("fields", {}) or {}).items():
                entry = fields.setdefault(fname, {"domain": [], "events": [], "value_of": {}})
                if raw["name"] not in entry["events"]:
                    entry["events"].append(raw["name"])
                for v in (dom if isinstance(dom, list) else [dom]):
                    if v not in entry["domain"]:
                        entry["domain"].append(v)
        return fields

    def _dedupe(self, transitions: List[Transition]) -> List[Transition]:
        seen = set()
        out: List[Transition] = []
        for t in transitions:
            key = (
                t.source_state,
                t.input_event,
                pred_to_str(t.guard),
                t.target_state,
                tuple(t.output_events),
                json.dumps(t.variable_updates, sort_keys=True),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(t)
        return out

    def _and(self, preds: List[Any]) -> Any:
        if not preds:
            return None
        if len(preds) == 1:
            return preds[0]
        return {"and": preds}
