"""RefineFSM intermediate representation (doc stage 1).

Core entities: CodeLocation, ProtocolEvent, ModelState, Transition, Model,
Counterexample, AuditFinding, ValidationRun, Evidence.

Every entity carries provenance, a validation status and a model version where
applicable; an LLM confidence score never substitutes for a validation status.
All entities serialize to plain JSON-compatible dicts matching the schemas in
``schemas/``.

The module also defines the small structured predicate / update language used
by guards, property conditions and refinement candidates, together with an
evaluator and an entailment checker (small bounded domains, z3 optional).
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

try:  # optional accelerator for feasibility / entailment
    import z3  # type: ignore

    HAVE_Z3 = True
except Exception:  # pragma: no cover - z3 is optional
    HAVE_Z3 = False


def stable_hash(*parts: Any) -> str:
    """Deterministic content hash (sha256, first 32 hex chars).

    Python's built-in ``hash()`` is salted per process: using it for trace
    ids, counterexample ids or snapshot hashes made identical runs produce
    different artifacts (6 identical demo runs once yielded 6 different
    final_model_hash values), which breaks cross-run comparison and repeated
    experiment statistics (doc section 10). All identity-bearing hashes go
    through this function instead.
    """
    payload = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------
# predicate language
# --------------------------------------------------------------------------
# Atomic predicate: {"var": name, "op": op, "value": v}   (persistent variable)
#                   {"field": name, "op": op, "value": v} (current input field)
#                   {"not": pred} / {"and": [p, ...]} / {"or": [p, ...]}
# Update: {"set": value} | {"add": int} | {"copy": var}


def pred_to_str(p: Any) -> str:
    """Human-readable rendering used in DOT output and evidence strings."""
    if p is None:
        return "true"
    if isinstance(p, str):
        return p
    if "not" in p:
        return f"!({pred_to_str(p['not'])})"
    if "and" in p:
        return "(" + " && ".join(pred_to_str(x) for x in p["and"]) + ")"
    if "or" in p:
        return "(" + " || ".join(pred_to_str(x) for x in p["or"]) + ")"
    name = p.get("var") or ("in." + p["field"])
    return f"{name} {p['op']} {p['value']!r}"


def _atom_value(atom: Dict[str, Any], env: Dict[str, Any]) -> Optional[Any]:
    """Resolve an atom's left-hand side against the environment, or None if
    the referenced name is unknown in this context (unknown != false)."""
    if "var" in atom:
        return env.get("var:" + atom["var"], _MISSING)
    if "field" in atom:
        return env.get("field:" + atom["field"], _MISSING)
    return None


_MISSING = object()

_OPS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "in": lambda a, b: a in b,
}


def eval_pred(p: Any, env: Dict[str, Any]) -> bool:
    """Evaluate a predicate. Unknown names make the atom False (we only
    evaluate over valuations the model itself declares)."""
    if p is None:
        return True
    if isinstance(p, str):
        return bool(p)
    if "not" in p:
        return not eval_pred(p["not"], env)
    if "and" in p:
        return all(eval_pred(x, env) for x in p["and"])
    if "or" in p:
        return any(eval_pred(x, env) for x in p["or"])
    op = _OPS[p["op"]]
    lhs = _atom_value(p, env)
    if lhs is _MISSING:
        return False
    try:
        return bool(op(lhs, p["value"]))
    except TypeError:
        return False


def pred_vars(p: Any, kind: str = "var") -> List[str]:
    """Collect names of referenced vars (kind='var') or fields (kind='field')."""
    out: List[str] = []
    if isinstance(p, dict):
        if kind == "var" and "var" in p:
            out.append(p["var"])
        if kind == "field" and "field" in p:
            out.append(p["field"])
        for key in ("not", "and", "or"):
            if key in p:
                sub = p[key] if isinstance(p[key], list) else [p[key]]
                for x in sub:
                    out.extend(pred_vars(x, kind))
    return out


def pred_consts(p: Any) -> List[Any]:
    if isinstance(p, dict):
        if "op" in p:
            v = p["value"]
            return list(v) if isinstance(v, (list, tuple)) else [v]
        out: List[Any] = []
        for key in ("not", "and", "or"):
            if key in p:
                sub = p[key] if isinstance(p[key], list) else [p[key]]
                for x in sub:
                    out.extend(pred_consts(x))
        return out
    return []


def _atom_to_z3(atom: Dict[str, Any], var_env: Dict[str, Any], field_env: Dict[str, Any]):
    lhs = z3.Int(atom["var"]) if "var" in atom and var_env.get(atom["var"], "int") == "int" else None
    if "var" in atom:
        t = var_env.get(atom["var"])
        if t == "int":
            lhs = z3.Int("var_" + atom["var"])
        elif t == "bool":
            lhs = z3.Bool("var_" + atom["var"])
        else:
            lhs = z3.String("var_" + atom["var"])
    else:
        ftype = field_env.get(atom["field"], "int")
        maker = {"int": z3.Int, "bool": z3.Bool}.get(ftype, z3.String)
        lhs = maker("field_" + atom["field"])
    v = atom["value"]
    if isinstance(lhs, z3.BoolRef):
        rhs = z3.BoolVal(bool(v))
    elif isinstance(lhs, z3.ArithRef):
        rhs = z3.IntVal(int(v))
    else:
        rhs = z3.StringVal(str(v))
    op = atom["op"]
    if op == "==":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    if op == "<":
        return lhs < rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == ">=":
        return lhs >= rhs
    raise ValueError(f"z3 backend does not support op {op!r}")


def pred_to_z3(p: Any, var_types: Dict[str, str], field_types: Dict[str, str]):
    """Convert predicate to a z3 expression. Returns None if conversion is not
    supported (caller must then fall back to enumeration)."""
    if p is None:
        return z3.BoolVal(True)
    if isinstance(p, str):
        return None
    if "not" in p:
        sub = pred_to_z3(p["not"], var_types, field_types)
        return z3.Not(sub) if sub is not None else None
    if "and" in p or "or" in p:
        key = "and" if "and" in p else "or"
        subs = [pred_to_z3(x, var_types, field_types) for x in p[key]]
        if any(s is None for s in subs):
            return None
        return z3.And(*subs) if key == "and" else z3.Or(*subs)
    try:
        return _atom_to_z3(p, var_types, field_types)
    except Exception:
        return None


def _candidate_values(preds: Iterable[Any], domains: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
    """Small candidate value sets per name: declared domain plus constants
    appearing in the predicates plus boundary values. Names are collected from
    BOTH namespaces (persistent vars and current input fields): a guard on an
    input field is as decidable as one on a variable."""
    names: Dict[str, List[Any]] = {}
    for p in preds:
        for kind in ("var", "field"):
            for n in pred_vars(p, kind):
                base = list(domains.get(n, [0, 1, 2]))
                extra = [c for c in pred_consts(p) if isinstance(c, (int, str, bool))]
                vals = list(dict.fromkeys(base + extra + [0, 1]))
                names[n] = vals
    return names


def _enumerate_sat(pred: Any, names: Dict[str, List[Any]], kind_of: Dict[str, str]) -> Optional[bool]:
    """Decide satisfiability by enumerating the bounded candidate space.
    Returns None if the predicate references a name we know nothing about."""
    refd = pred_vars(pred, "var") + pred_vars(pred, "field")
    for n in refd:
        if n not in names:
            return None
    keys = list(names.keys())
    if not keys:
        return eval_pred(pred, {})
    for combo in itertools.product(*(names[k] for k in keys)):
        env: Dict[str, Any] = {}
        for k, v in zip(keys, combo):
            env[("var:" if kind_of.get(k, "var") == "var" else "field:") + k] = v
        if eval_pred(pred, env):
            return True
    return False


class PredicateEngine:
    """Satisfiability / entailment over the predicate language.

    Uses z3 when available, falls back to bounded enumeration otherwise.
    Entailment ``a => b`` is checked as ``a && !b`` unsat.
    """

    def __init__(self, var_decls: Dict[str, Dict[str, Any]], input_fields: Dict[str, Dict[str, Any]]):
        self.var_decls = var_decls
        self.input_fields = input_fields
        self.var_domains = {
            name: decl.get("domain", ([True, False] if decl["type"] == "bool" else [0, 1, 2]))
            for name, decl in var_decls.items()
        }
        self.field_domains = {
            name: (decl if isinstance(decl, list) else decl.get("domain", [0, 1, 2]))
            for name, decl in input_fields.items()
        }

    def _types(self, kind: str) -> Dict[str, str]:
        src = self.var_decls if kind == "var" else self.input_fields
        out: Dict[str, str] = {}
        for n, d in src.items():
            if kind == "var":
                out[n] = d["type"]
                continue
            # input-field declarations carry a domain, not always a type;
            # infer it so string enums (e.g. reason: [short, bad_type,
            # over_max]) are not handed to z3 as ints
            t = d.get("type") if isinstance(d, dict) else None
            if not t:
                dom = d.get("domain", []) if isinstance(d, dict) else (
                    d if isinstance(d, list) else [])
                if dom and all(isinstance(v, bool) for v in dom):
                    t = "bool"
                elif dom and all(isinstance(v, str) for v in dom):
                    t = "string"
                else:
                    t = "int"
            out[n] = t
        return out

    def _domains_for(self, preds: List[Any], kind: str) -> Dict[str, List[Any]]:
        src = self.var_domains if kind == "var" else self.field_domains
        return _candidate_values(preds, src)

    def _kind_of(self, pred: Any) -> Dict[str, str]:
        out = {}
        for n in pred_vars(pred, "var"):
            out[n] = "var"
        for n in pred_vars(pred, "field"):
            out[n] = "field"
        return out

    def _decide(self, pred: Any) -> Optional[bool]:
        """SAT check; None = cannot decide (unknown names are treated as
        absent domains)."""
        kinds = self._kind_of(pred)
        if not kinds:
            return eval_pred(pred, {})
        if HAVE_Z3:
            converted = pred_to_z3(pred, self._types("var"), self._types("field"))
            if converted is not None:
                s = z3.Solver()
                s.add(converted)
                res = s.check()
                if res == z3.sat:
                    return True
                if res == z3.unsat:
                    return False
                return None
        # merge candidate values across var/field namespaces
        names: Dict[str, List[Any]] = {}
        vd = self._domains_for([pred], "var") if pred_vars(pred, "var") else {}
        fd = self._domains_for([pred], "field") if pred_vars(pred, "field") else {}
        names.update(vd)
        names.update(fd)
        # rebuild merged candidate space jointly
        merged = _candidate_values([pred], {**self.var_domains, **self.field_domains})
        return _enumerate_sat(pred, merged, kinds)

    def sat(self, pred: Any) -> Optional[bool]:
        return self._decide(pred)

    def entails(self, a: Any, b: Any) -> Optional[bool]:
        """Does a entail b (over the bounded declared domains)? None = unknown."""
        if b is None or b is True:
            return True
        neg_b: Any = {"not": b}
        if a is None or a is True:
            return not self._decide_bounded(neg_b)
        conj: Any = {"and": [a, neg_b]}
        d = self._decide(conj)
        if d is None:
            return None
        return not d

    def _decide_bounded(self, pred: Any) -> bool:
        """True if pred is satisfiable over ALL declared domain values of its
        referenced names (strict enumeration; conservative False when any
        referenced name lacks a declared domain)."""
        merged = {**self.var_domains, **self.field_domains}
        refd = pred_vars(pred, "var") + pred_vars(pred, "field")
        for n in refd:
            if n not in merged or not merged[n]:
                return False
        kinds = self._kind_of(pred)
        return bool(_enumerate_sat(pred, merged, kinds))


# --------------------------------------------------------------------------
# updates
# --------------------------------------------------------------------------


def apply_updates(vars_state: Dict[str, Any], updates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    new = dict(vars_state)
    for name, upd in (updates or {}).items():
        if "set" in upd:
            new[name] = upd["set"]
        elif "add" in upd:
            new[name] = new.get(name, 0) + upd["add"]
        elif "copy" in upd:
            new[name] = new.get(upd["copy"])
    return new


# --------------------------------------------------------------------------
# evidence store
# --------------------------------------------------------------------------


@dataclass
class Evidence:
    """A citable piece of evidence: source range, RFC clause, replay trace..."""

    id: str
    kind: str  # source | rfc | replay | model | llm
    location: str = ""
    content: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class EvidenceStore:
    """Allocates stable evidence ids (ev-0001...) with content-hash dedupe."""

    def __init__(self) -> None:
        self._by_key: Dict[str, Evidence] = {}
        self._order: List[Evidence] = []

    def add(self, kind: str, location: str = "", content: str = "", **meta: Any) -> Evidence:
        key = hashlib.sha256(
            json.dumps([kind, location, content, meta], sort_keys=True, default=str).encode()
        ).hexdigest()
        if key in self._by_key:
            return self._by_key[key]
        ev = Evidence(id=f"ev-{len(self._order) + 1:04d}", kind=kind, location=location, content=content, meta=meta)
        self._by_key[key] = ev
        self._order.append(ev)
        return ev

    def all(self) -> List[Evidence]:
        return list(self._order)

    def get(self, ev_id: str) -> Optional[Evidence]:
        for ev in self._order:
            if ev.id == ev_id:
                return ev
        return None

    def to_dicts(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self._order]


# --------------------------------------------------------------------------
# core entities
# --------------------------------------------------------------------------


@dataclass
class CodeLocation:
    file: str
    function: str
    line_start: int = 0
    line_end: int = 0
    node_id: str = ""  # CFG/basic-block style id when available

    def to_str(self) -> str:
        line = f":{self.line_start}" + (f"-{self.line_end}" if self.line_end > self.line_start else "")
        return f"{self.file}:{self.function}{line}"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ProtocolEvent:
    name: str
    direction: str  # in | out
    category: str = ""  # abstraction category, e.g. "handshake"
    observable: bool = True  # protocol-boundary observable vs internal analysis event
    rfc_clause: str = ""
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ModelState:
    id: str
    protocol_phase: str
    control_locations: List[CodeLocation] = field(default_factory=list)
    persistent_predicates: List[str] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)
    abstraction_version: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "protocol_phase": self.protocol_phase,
            "control_locations": [cl.to_dict() for cl in self.control_locations],
            "persistent_predicates": list(self.persistent_predicates),
            "evidence": list(self.evidence),
            "abstraction_version": self.abstraction_version,
        }


@dataclass
class Transition:
    """Doc 7.2: every transition carries at least these fields."""

    source_state: str
    input_event: str
    guard: Any  # predicate | None (=true)
    target_state: str
    source_locations: List[str] = field(default_factory=list)
    variable_updates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    output_events: List[str] = field(default_factory=list)
    rfc_evidence: List[str] = field(default_factory=list)
    validation_status: str = "initial"
    trace_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class Model:
    version: int = 0
    parent_version: Optional[int] = None
    parent_hash: str = ""  # hash-chain link to the snapshot this one refines
    initial_state: str = "START"
    variables: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    input_fields: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    states: List[ModelState] = field(default_factory=list)
    transitions: List[Transition] = field(default_factory=list)
    version_hash: str = ""

    def state(self, sid: str) -> Optional[ModelState]:
        for s in self.states:
            if s.id == sid:
                return s
        return None

    def snapshot_hash(self) -> str:
        """Structural content hash: covers model structure and the parent
        link (hash chain), and deliberately excludes per-transition
        ``validation_status`` — verification marks evolve after commit and
        must never rewrite a committed snapshot's identity (doc stage 8)."""
        payload = json.dumps(
            {
                "parent_version": self.parent_version,
                "parent_hash": self.parent_hash,
                "initial_state": self.initial_state,
                "variables": self.variables,
                "input_fields": self.input_fields,
                "states": [s.to_dict() for s in self.states],
                "transitions": [
                    {k: v for k, v in t.to_dict().items() if k != "validation_status"}
                    for t in self.transitions
                ],
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "version_hash": self.version_hash or self.snapshot_hash(),
            "parent_version": self.parent_version,
            "parent_hash": self.parent_hash,
            "initial_state": self.initial_state,
            "variables": self.variables,
            "input_fields": self.input_fields,
            "states": [s.to_dict() for s in self.states],
            "transitions": [t.to_dict() for t in self.transitions],
        }

    def clone(self, new_version: int) -> "Model":
        m = Model(
            version=new_version,
            parent_version=self.version,
            parent_hash=self.version_hash,
            initial_state=self.initial_state,
            variables=json.loads(json.dumps(self.variables)),
            input_fields=json.loads(json.dumps(self.input_fields)),
            states=[
                ModelState(
                    id=s.id,
                    protocol_phase=s.protocol_phase,
                    control_locations=list(s.control_locations),
                    persistent_predicates=list(s.persistent_predicates),
                    evidence=list(s.evidence),
                    abstraction_version=s.abstraction_version,
                )
                for s in self.states
            ],
            transitions=[Transition(**t.to_dict()) for t in self.transitions],
        )
        m.version_hash = m.snapshot_hash()
        return m


@dataclass
class AuditFinding:
    """Doc 6.5 local compliance audit record (schema: schemas/audit.schema.json)."""

    source_location: str  # file:function:line
    condition: str
    observed_result: str
    rfc_clause: str
    compliance_judgment: str  # compliant | violation | unresolved
    future_effect: str  # none | persistent-state | caller-control-flow | output
    evidence: List[str] = field(default_factory=list)
    refinement_candidate: Optional[Dict[str, Any]] = None
    id: str = ""
    replay_run_id: str = ""  # set when a ValidationRun confirmed/refuted it

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AuditFinding":
        return AuditFinding(**d)


@dataclass
class ValidationRun:
    """Doc 7.4: a replay / feasibility run with full provenance."""

    id: str
    kind: str  # feasibility | replay
    subject: str  # counterexample id / audit finding id / transition trace id
    result: str  # pass | fail | error | infeasible
    reproducible: bool = False
    runs: int = 0
    failure_category: str = ""
    log: str = ""
    observable_trace: List[Dict[str, Any]] = field(default_factory=list)
    source_version: str = ""
    build_config: str = ""
    inputs_file: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class Counterexample:
    """Schema: schemas/counterexample.schema.json."""

    id: str
    property_id: str
    kind: str  # model-checker | probe | escalation
    events: List[Dict[str, Any]]  # [{event, fields}]
    path: List[Dict[str, Any]] = field(default_factory=list)  # [{phase, vars}]
    outputs: List[str] = field(default_factory=list)
    source_locations: List[str] = field(default_factory=list)
    classification: Optional[str] = None
    classification_evidence: List[str] = field(default_factory=list)
    replay: Optional[Dict[str, Any]] = None
    status: str = "open"
    model_version: str = ""
    dedupe_key: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def dedupe(self, initial_vars: Optional[Dict[str, Any]] = None) -> str:
        """Stable key: property + event sequence + field valuations + pre-state
        of the first step.

        Traces without a recorded path (probes) implicitly start from the
        model's initial state, so callers pass ``initial_vars`` to make their
        keys comparable with model-checker traces from the same start state.
        The field valuation is part of the key: two valuations of the same
        event sequence are different traces and must not be conflated.
        """
        if self.path:
            first_vars = self.path[0]["vars"]
        else:
            first_vars = dict(initial_vars or {})
        payload = json.dumps(
            [self.property_id,
             [(e["event"], e.get("fields", {}) or {}) for e in self.events],
             first_vars],
            sort_keys=True,
        )
        self.dedupe_key = hashlib.sha256(payload.encode()).hexdigest()[:16]
        return self.dedupe_key
