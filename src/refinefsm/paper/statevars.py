"""§5.1 V_state acquisition.

Pipeline:

1. source extraction (C structs/globals/dispatch summaries; Python class
   attributes) -> ``Extraction`` with ``raw_count = |V_raw|``;
2. LLM selection over the candidate fields (closed-world JSON; repeated
   calls + majority) -> ``SelectionResult``;
3. happy-flow snapshot comparison + write-back replay -> ``VStateResult``
   (``V_state`` / ``V_non`` / ``V_und``), including the counter-like
   filter that keeps unbounded counters out of Eq. 1's snapshot.

The C parser is deliberately dependency-free and approximate; the
production path (M2) uses clang record layouts / ``llvm-dwarfdump`` inside
the container.  Its limitations are disclosed in ``Extraction.note``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Protocol

from .abstraction import (OVERFLOW_BUCKET, BoundedDomainSpec,
                          StateSnapshotAbstractor, abstract_state_value)
from .experiments import Decision, extract_constants, parse_decision

__all__ = [
    "OVERFLOW_BUCKET",
    "BoundedDomainSpec",
    "abstract_state_value",
    "StateSnapshotAbstractor",
    "CandidateField",
    "DispatchSummary",
    "Extraction",
    "CSourceExtractor",
    "PySourceExtractor",
    "StateVariableSelector",
    "SelectionResult",
    "SessionHarness",
    "FieldVerdict",
    "VStateResult",
    "VStateVerifier",
    "build_funnel",
]


def _decision_from_dict(raw):
    if isinstance(raw, Decision):
        return raw
    if isinstance(raw, Mapping):
        return Decision.from_dict(raw)
    return raw


@dataclass(frozen=True)
class CandidateField:
    id: str
    owner: str
    path: str
    ctype: str = ""
    kind: str = "field"
    reads: tuple = ()
    writes: tuple = ()
    gates: tuple = ()
    sites: tuple = ()
    reachable_from: tuple = ()
    decisions: tuple = ()

    def to_dict(self) -> dict:
        return {"id": self.id, "owner": self.owner, "path": self.path,
                "ctype": self.ctype, "kind": self.kind,
                "reads": list(self.reads), "writes": list(self.writes),
                "gates": list(self.gates), "sites": list(self.sites),
                "reachable_from": list(self.reachable_from),
                "decisions": [d.to_dict() if hasattr(d, "to_dict") else d
                              for d in self.decisions]}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "CandidateField":
        return cls(
            id=str(raw["id"]), owner=str(raw.get("owner", "")),
            path=str(raw.get("path", raw["id"])),
            ctype=str(raw.get("ctype", "")), kind=str(raw.get("kind", "field")),
            reads=tuple(raw.get("reads") or ()),
            writes=tuple(raw.get("writes") or ()),
            gates=tuple(raw.get("gates") or ()),
            sites=tuple(raw.get("sites") or ()),
            reachable_from=tuple(raw.get("reachable_from") or ()),
            decisions=tuple(_decision_from_dict(d)
                            for d in (raw.get("decisions") or ())))


@dataclass(frozen=True)
class DispatchSummary:
    function: str
    conditions: tuple = ()
    callees: tuple = ()
    site: str = ""

    def to_dict(self) -> dict:
        return {"function": self.function,
                "conditions": list(self.conditions),
                "callees": list(self.callees), "site": self.site}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "DispatchSummary":
        return cls(function=str(raw.get("function", "")),
                   conditions=tuple(raw.get("conditions") or ()),
                   callees=tuple(raw.get("callees") or ()),
                   site=str(raw.get("site", "")))


@dataclass
class Extraction:
    target: str
    source_root: str
    entry_points: tuple = ()
    candidates: tuple = ()
    dispatches: tuple = ()
    note: str = ""

    def __post_init__(self) -> None:
        self.entry_points = tuple(self.entry_points)
        self.candidates = tuple(self.candidates)
        self.dispatches = tuple(self.dispatches)

    @property
    def raw_count(self) -> int:
        return len(self.candidates)

    def by_id(self) -> dict:
        return {c.id: c for c in self.candidates}

    def to_dict(self) -> dict:
        return {"target": self.target, "source_root": self.source_root,
                "entry_points": list(self.entry_points),
                "raw_count": self.raw_count,
                "candidates": [c.to_dict() for c in self.candidates],
                "dispatches": [d.to_dict() for d in self.dispatches],
                "note": self.note}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Extraction":
        return cls(
            target=str(raw.get("target", "")),
            source_root=str(raw.get("source_root", "")),
            entry_points=tuple(raw.get("entry_points") or ()),
            candidates=tuple(CandidateField.from_dict(c)
                             for c in raw.get("candidates", ())),
            dispatches=tuple(DispatchSummary.from_dict(d)
                             for d in raw.get("dispatches", ())),
            note=str(raw.get("note", "")))


# ---------------------------------------------------------------------------
# source extraction
# ---------------------------------------------------------------------------

def _brace_body(text: str, start: int) -> tuple[str, int]:
    depth = 1
    i = start
    while i < len(text) and depth:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    return text[start:i - 1], i


def _line_of(text: str, pos: int) -> int:
    return text[:pos].count("\n") + 1


_CTYPE = r"[\w\s\*]+?"


class CSourceExtractor:
    """Approximate C struct/global/dispatch extractor (fixture-grade)."""

    def __init__(self, target: str, source_root: str,
                 entry_points: Iterable[str] = (),
                 settle_names: Iterable[str] = ()) -> None:
        self.target = target
        self.source_root = source_root
        self.entry_points = tuple(entry_points)
        self.settle_names = set(settle_names)

    def _files(self) -> list[str]:
        if os.path.isfile(self.source_root):
            return [self.source_root]
        out = []
        for root, _dirs, names in os.walk(self.source_root):
            for n in names:
                if n.endswith((".c", ".h")):
                    out.append(os.path.join(root, n))
        return sorted(out)

    def run(self) -> Extraction:
        structs: dict[str, list[dict]] = {}
        typedefs: dict[str, str] = {}
        all_consts: dict[str, int] = {}
        globals_: list[CandidateField] = []
        functions: dict[str, str] = {}
        sites: dict[tuple[str, str], list[str]] = {}
        for path in self._files():
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            all_consts.update(extract_constants(text))
            rel = os.path.relpath(path, os.path.dirname(self.source_root)
                                  or ".")
            for m in re.finditer(
                    r"typedef\s+struct\s+(\w+)\s+(\w+)\s*;", text):
                typedefs[m.group(2)] = m.group(1)
            # `typedef struct tag { ... } Alias;` (the alias follows the
            # closing brace on the same declaration).
            for m in re.finditer(r"typedef\s+struct\s+(\w+)\s*\{", text):
                _body, close = _brace_body(text, m.end())
                tail = text[close:close + 120]
                nm = re.match(r"\s*(\w+)\s*;", tail)
                if nm:
                    typedefs[nm.group(1)] = m.group(1)
            for m in re.finditer(r"\bstruct\s+(\w+)\s*\{", text):
                body, _end = _brace_body(text, m.end())
                # Comments are legal between fields (`...; /* where we are */
                # OSSL_STATEM statem;`); strip them before the declaration
                # split or the field is silently dropped.
                body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
                body = re.sub(r"//[^\n]*", " ", body)
                owner = m.group(1)
                line = _line_of(text, m.start())
                for decl in body.split(";"):
                    # Normalize pointer spacing so `NESTED *ptr` parses as
                    # ctype `NESTED *` + name `ptr`.
                    decl = " ".join(decl.replace("*", " * ").split())
                    if not decl:
                        continue
                    fm = re.match(
                        r"(" + _CTYPE + r")\s+(\w+)\s*:\s*(\d+)$", decl)
                    kind = "bitfield" if fm else "field"
                    if not fm:
                        fm = re.match(
                            r"(" + _CTYPE + r")\s+(\w+)"
                            r"(?:\[[^\]]*\])?$", decl)
                    if not fm:
                        continue
                    ctype = " ".join(fm.group(1).split())
                    name = fm.group(2)
                    if name in ("return", "if", "for", "while", "switch"):
                        continue
                    structs.setdefault(owner, []).append({
                        "name": name, "ctype": ctype, "kind": kind,
                        "site": f"{rel}:{line}", "owner": owner})
                    sites.setdefault((owner, name), []).append(
                        f"{rel}:{line}")
            for m in re.finditer(
                    r"(?:^|\n)\s*(?:static\s+)?(" + _CTYPE +
                    r")\s+(\w+)(?:\[[^\]]*\])?\s*;", text):
                name = m.group(2)
                if name in ("return",):
                    continue
                gid = f"{name}"
                globals_.append(CandidateField(
                    id=gid, owner="<global>", path=gid,
                    ctype=" ".join(m.group(1).split()), kind="global",
                    sites=(f"{rel}:{_line_of(text, m.start())}",)))
            for m in re.finditer(
                    r"(?:^|\n)\s*(?:static\s+)?(?:inline\s+)?"
                    r"[\w\s\*]+?\b(\w+)\s*\(([^;{}]*)\)\s*\{", text):
                name = m.group(1)
                if name in ("if", "for", "while", "switch", "return"):
                    continue
                body, _end = _brace_body(text, m.end())
                functions[name] = body
        # Lift the branch decisions over session-context fields.
        decisions_by_name: dict[str, list] = {}
        for fname, body in functions.items():
            for cond in re.findall(r"\b(?:if|switch)\s*\(([^)]*)\)", body):
                d = parse_decision(cond, all_consts)
                if d is not None:
                    decisions_by_name.setdefault(d.var, []).append(d)
        # Candidates: struct fields with read/write/gate evidence.
        candidates: list[CandidateField] = list(globals_)
        dispatches: list[DispatchSummary] = []
        gates_by_field: dict[str, set] = {}
        reads_by_field: dict[str, set] = {}
        writes_by_field: dict[str, set] = {}
        for fname, body in sorted(functions.items()):
            branches = [c.strip() for _kw, c in re.findall(
                r"\b(if|switch)\s*\(([^)]*)\)", body)]
            if branches:
                dispatches.append(DispatchSummary(
                    function=fname, conditions=tuple(branches),
                    site=f"function:{fname}"))
            for owner, fields in structs.items():
                for f in fields:
                    name = f["name"]
                    if re.search(r"(?:->|\.)\s*" + re.escape(name) +
                                 r"\s*=", body):
                        writes_by_field.setdefault(name, set()).add(fname)
                    if re.search(r"(?:->|\.)\s*" + re.escape(name) +
                                 r"\b", body):
                        reads_by_field.setdefault(name, set()).add(fname)
                    if any(re.search(r"\b" + re.escape(name) + r"\b", c)
                           for c in branches):
                        gates_by_field.setdefault(name, set()).add(fname)
        for owner, fields in sorted(structs.items()):
            for f in fields:
                name = f["name"]
                if name in self.settle_names and not (
                        name in gates_by_field or name in writes_by_field):
                    continue
                candidates.append(CandidateField(
                    id=f"{owner}.{name}", owner=owner,
                    path=f"{owner}.{name}", ctype=f["ctype"],
                    kind=f["kind"],
                    reads=tuple(sorted(reads_by_field.get(name, ()))),
                    writes=tuple(sorted(writes_by_field.get(name, ()))),
                    gates=tuple(sorted(gates_by_field.get(name, ()))),
                    sites=tuple(sites.get((owner, name), ())),
                    reachable_from=tuple(sorted(
                        reads_by_field.get(name, ()))),
                    decisions=tuple(decisions_by_name.get(name, ())),
                ))
        entries = self.entry_points or tuple(
            n for n in functions
            if re.search(r"recv|read|process|handle|dispatch", n))
        self.structs = {owner: tuple(fields)
                        for owner, fields in structs.items()}
        self.sites = dict(sites)
        self.typedefs = dict(typedefs)
        self.constants = dict(all_consts)
        self.decisions = dict(decisions_by_name)
        return Extraction(
            target=self.target, source_root=self.source_root,
            entry_points=tuple(entries), candidates=tuple(candidates),
            dispatches=tuple(dispatches),
            note=("regex fallback parser; the Clang AST path lives in "
                  "refinefsm.paper.ast_fields"))

    def recursive_candidates(self, owner: str, max_depth: int = 4,
                             follow_pointers: bool = False) -> tuple:
        """Recursively expand struct-valued fields of ``owner``.

        The paper's |V_raw| counts *fields*, including nested
        ``options``/``keys``/``buffers`` structs, not just the owner's
        top-level declarations.  Typedef names (e.g. OpenSSL's
        ``OSSL_STATEM`` -> ``ossl_statem_st``) are resolved; pointer fields
        are followed only when ``follow_pointers`` is set (OpenSSL's
        ``SSL3_STATE *s3`` is a session-context substructure, but opaque
        pointers are deliberately not followed).  Recursion stops at
        ``max_depth`` and on repeated struct types.
        """
        root = self.typedefs.get(owner, owner)
        out: list[CandidateField] = []
        seen: set[str] = {root}

        def tag_of(ctype: str) -> str:
            c = ctype.replace("struct ", "").replace("*", "").strip()
            return self.typedefs.get(c, c)

        def walk(struct: str, base: str, depth: int) -> None:
            for f in self.structs.get(struct, ()):
                path = f"{base}.{f['name']}" if base else f["name"]
                out.append(CandidateField(
                    id=f"{root}.{path}", owner=root, path=path,
                    ctype=f.get("ctype", ""), kind=f.get("kind", "field"),
                    sites=tuple(self.sites.get((struct, f["name"]), ())),
                    decisions=tuple(self.decisions.get(f["name"], ()))))
                ctype = str(f.get("ctype", ""))
                tag = tag_of(ctype)
                if (depth < max_depth
                        and (follow_pointers or "*" not in ctype)
                        and tag in self.structs and tag not in seen):
                    seen.add(tag)
                    walk(tag, path, depth + 1)
                    seen.discard(tag)

        walk(root, "", 1)
        return tuple(out)


class PySourceExtractor:
    """Python AST extractor for a session/connection class."""

    def __init__(self, target: str, path: str,
                 class_name: Optional[str] = None,
                 entry_methods: Iterable[str] = ()) -> None:
        self.target = target
        self.path = path
        self.class_name = class_name
        self.entry_methods = tuple(entry_methods)

    def run(self) -> Extraction:
        with open(self.path, "r", encoding="utf-8") as fh:
            text = fh.read()
        tree = ast.parse(text)
        candidates: list[CandidateField] = []
        dispatches: list[DispatchSummary] = []
        entries = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if self.class_name and node.name != self.class_name:
                continue
            reads: dict[str, set] = {}
            writes: dict[str, set] = {}
            gates: dict[str, set] = {}
            for fn in node.body:
                if not isinstance(fn, (ast.FunctionDef,
                                       ast.AsyncFunctionDef)):
                    continue
                body = fn.body
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Attribute) and \
                            isinstance(sub.value, ast.Name) and \
                            sub.value.id == "self":
                        reads.setdefault(sub.attr, set()).add(fn.name)
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            for a in ast.walk(tgt):
                                if isinstance(a, ast.Attribute) and \
                                        isinstance(a.value, ast.Name) and \
                                        a.value.id == "self":
                                    writes.setdefault(
                                        a.attr, set()).add(fn.name)
                branches = []
                for sub in ast.walk(fn):
                    if isinstance(sub, (ast.If,)):
                        try:
                            cond = ast.unparse(sub.test)
                        except Exception:
                            cond = ""
                        if cond:
                            branches.append(cond)
                            for attr in reads:
                                if re.search(r"\b" + re.escape(attr) + r"\b",
                                             cond):
                                    gates.setdefault(
                                        attr, set()).add(fn.name)
                if branches:
                    dispatches.append(DispatchSummary(
                        function=fn.name, conditions=tuple(branches),
                        site=f"{os.path.basename(self.path)}:{fn.lineno}"))
                if re.search(r"recv|read|parse|process|handle|dispatch",
                             fn.name):
                    entries.append(fn.name)
            for attr in sorted(reads):
                candidates.append(CandidateField(
                    id=f"{node.name}.{attr}", owner=node.name,
                    path=f"{node.name}.{attr}", ctype="attribute",
                    kind="attribute",
                    reads=tuple(sorted(reads[attr])),
                    writes=tuple(sorted(writes.get(attr, ()))),
                    gates=tuple(sorted(gates.get(attr, ()))),
                    sites=(f"{os.path.basename(self.path)}:class "
                           f"{node.name}",),
                    reachable_from=tuple(entries)))
        return Extraction(
            target=self.target, source_root=self.path,
            entry_points=tuple(entries or self.entry_methods),
            candidates=tuple(candidates), dispatches=tuple(dispatches),
            note="Python ast extractor")


# ---------------------------------------------------------------------------
# LLM selection
# ---------------------------------------------------------------------------

@dataclass
class SelectionResult:
    protocol: str
    role: str
    v_state: tuple
    v_und: tuple
    rejected: tuple
    repeats: int
    jaccard: tuple = ()
    raw: tuple = ()
    note: str = ""
    model: str = ""
    prompt_hash: str = ""

    def to_dict(self) -> dict:
        return {"protocol": self.protocol, "role": self.role,
                "v_state": list(self.v_state), "v_und": list(self.v_und),
                "rejected": list(self.rejected),
                "repeats": self.repeats,
                "jaccard": list(self.jaccard),
                "model": self.model,
                "prompt_hash": self.prompt_hash,
                "note": self.note}


class StateVariableSelector:
    def __init__(self, backend, *, repeats: int = 3) -> None:
        self.backend = backend
        self.repeats = max(1, int(repeats))

    def _payload(self, extraction: Extraction, protocol: str,
                 role: str) -> dict:
        return {
            "protocol": protocol, "role": role,
            "entry_points": list(extraction.entry_points),
            "candidate_fields": [c.to_dict()
                                 for c in extraction.candidates],
            "dispatches": [d.to_dict() for d in extraction.dispatches],
        }

    def select(self, extraction: Extraction, protocol: str = "",
               role: str = "") -> SelectionResult:
        allowed = {c.id for c in extraction.candidates}
        payload = self._payload(extraction, protocol, role)
        responses = []
        for _ in range(self.repeats):
            try:
                responses.append(
                    self.backend.complete_json("select_state_variables",
                                               payload))
            except Exception as exc:  # noqa: BLE001
                responses.append({"error": str(exc)})
        seen_v: dict[str, int] = {}
        und: dict[str, dict] = {}
        for resp in responses:
            if not isinstance(resp, dict):
                continue
            for item in resp.get("v_state", ()) or ():
                if not isinstance(item, dict):
                    continue
                fid = item.get("id")
                if fid in allowed:
                    seen_v[fid] = seen_v.get(fid, 0) + 1
            for item in resp.get("v_und", ()) or ():
                if isinstance(item, dict) and item.get("id") in allowed:
                    und[item["id"]] = item
        # Keep ids voted by a majority (ties: at least half).
        threshold = max(1, (self.repeats + 1) // 2)
        v_ids = {fid for fid, count in seen_v.items()
                 if count >= threshold}
        v_und_ids = set(und) - v_ids
        rejected = [{"id": c.id, "why": "not selected"}
                    for c in extraction.candidates
                    if c.id not in v_ids and c.id not in v_und_ids]
        # Jaccard between each response's v_state set.
        sets = []
        for resp in responses:
            if isinstance(resp, dict):
                sets.append({i.get("id") for i in
                             (resp.get("v_state") or ())
                             if i.get("id") in allowed})
        jac = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                union = sets[i] | sets[j]
                jac.append(len(sets[i] & sets[j]) / len(union)
                           if union else 1.0)
        errors = [str(r.get("error"))
                  for r in responses
                  if isinstance(r, dict) and "error" in r]
        return SelectionResult(
            protocol=protocol, role=role,
            v_state=tuple(sorted(v_ids)),
            v_und=tuple(sorted(v_und_ids)),
            rejected=tuple(rejected), repeats=self.repeats,
            jaccard=tuple(jac), raw=tuple(responses),
            model=str(getattr(self.backend, "model", "")),
            prompt_hash=hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16],
            note=("" if not errors else
                  "backend_error:" + errors[0][:200]))


# ---------------------------------------------------------------------------
# happy-flow + write-back verification
# ---------------------------------------------------------------------------

class SessionHarness(Protocol):
    def reset(self) -> None: ...
    def state(self) -> dict: ...
    def step(self, symbol: str) -> dict: ...
    def set_state(self, name: str, value) -> bool: ...


@dataclass(frozen=True)
class FieldVerdict:
    field: str
    verdict: str  # causal|no-effect|read-only|dormant|counter-like|absent
    distinct_values: int = 0
    changed_steps: tuple = ()
    trials: tuple = ()

    def to_dict(self) -> dict:
        return {"field": self.field, "verdict": self.verdict,
                "distinct_values": self.distinct_values,
                "changed_steps": list(self.changed_steps),
                "trials": list(self.trials)}


@dataclass
class VStateResult:
    fields: tuple
    v_state: tuple
    v_non: tuple
    v_und: tuple
    baseline_outputs: tuple = ()
    baseline_states: tuple = ()
    counter_threshold: int = 16

    def to_dict(self) -> dict:
        return {"fields": [v.to_dict() for v in self.fields],
                "v_state": list(self.v_state),
                "v_non": list(self.v_non),
                "v_und": list(self.v_und),
                "counter_threshold": self.counter_threshold}


class VStateVerifier:
    """Happy-flow changes + write-back replay (the paper's §5.1 check)."""

    def __init__(self, harness: SessionHarness, happy_flow: Iterable[str],
                 fields: Iterable[str], *,
                 counter_threshold: int = 16,
                 semantic_axes: Iterable[str] = ()) -> None:
        self.harness = harness
        self.happy_flow = tuple(happy_flow)
        self.fields = tuple(fields)
        self.counter_threshold = int(counter_threshold)
        self.semantic_axes = set(semantic_axes)

    def _run(self, prefix: tuple, override: Optional[tuple] = None):
        self.harness.reset()
        for sym in prefix:
            self.harness.step(sym)
        if override is not None:
            if not self.harness.set_state(*override):
                return None
        return self.harness.step(self.happy_flow[len(prefix)])

    def verify(self) -> VStateResult:
        self.harness.reset()
        state_fn = getattr(self.harness, "state", None)
        initial = dict(state_fn()) if callable(state_fn) else {}
        baseline = [self.harness.step(s) for s in self.happy_flow]
        states = [dict(obs.get("state", {})) for obs in baseline]
        if not initial and states:
            initial = dict(states[0])
        fields: list[FieldVerdict] = []
        v_state, v_non, v_und = [], [], []
        for field in self.fields:
            if not states or field not in states[0]:
                fields.append(FieldVerdict(field, "absent"))
                v_und.append(field)
                continue
            values = [s.get(field) for s in states]
            distinct = len(set(map(repr, values)))
            changed = tuple(i for i in range(1, len(values))
                            if values[i] != values[i - 1])
            if distinct > self.counter_threshold:
                fields.append(FieldVerdict(field, "counter-like",
                                           distinct, changed))
                v_und.append(field)
                continue
            if not changed:
                fields.append(FieldVerdict(field, "dormant", distinct,
                                           changed))
                v_und.append(field)
                continue
            active = tuple(i for i in range(1, len(values))
                           if values[i] != initial.get(field))
            if not active:
                fields.append(FieldVerdict(field, "cycles-to-initial",
                                           distinct, changed))
                v_und.append(field)
                continue
            trials = []
            causal = False
            readonly = False
            for i in active:
                base = baseline[i]
                got = self._run(tuple(self.happy_flow[:i]),
                                override=(field, initial.get(field)))
                if got is None:
                    readonly = True
                    trials.append({"step": i, "set": False})
                    continue
                same = (got.get("out") == base.get("out")
                        and got.get("err") == base.get("err")
                        and {k: v for k, v in got.get("state", {}).items()
                             if k != field}
                        == {k: v for k, v in base.get("state", {}).items()
                            if k != field})
                trials.append({"step": i, "set": True, "same": same})
                if not same:
                    causal = True
            if readonly and not causal:
                fields.append(FieldVerdict(field, "read-only", distinct,
                                           changed, tuple(trials)))
                v_und.append(field)
            elif causal:
                fields.append(FieldVerdict(field, "causal", distinct,
                                           changed, tuple(trials)))
                v_state.append(field)
            elif field in self.semantic_axes:
                # A semantic state axis can be redundant with another axis
                # (e.g. handShakeState alongside acceptState): restoring it
                # alone changes nothing, but the field still encodes the
                # protocol phase.  Keep it in V_state and disclose the
                # redundancy instead of misclassifying it as V_non.
                fields.append(FieldVerdict(field, "redundant", distinct,
                                           changed, tuple(trials)))
                v_state.append(field)
            else:
                fields.append(FieldVerdict(field, "no-effect", distinct,
                                           changed, tuple(trials)))
                v_non.append(field)
        return VStateResult(
            fields=tuple(fields), v_state=tuple(v_state),
            v_non=tuple(v_non), v_und=tuple(v_und),
            baseline_outputs=tuple(o.get("out") for o in baseline),
            baseline_states=tuple(states),
            counter_threshold=self.counter_threshold)


def build_funnel(extraction: Extraction, selection: SelectionResult,
                 result: VStateResult,
                 truth: Optional[Iterable[str]] = None) -> dict:
    truth_set = set(truth or ())
    vstate = set(result.v_state)
    out = {
        "raw_candidates": extraction.raw_count,
        "llm_selected": len(selection.v_state) + len(selection.v_und),
        "verified_state": len(result.v_state),
        "undecided": len(result.v_und),
        "nonstate": len(result.v_non),
        "counter_like": sum(1 for v in result.fields
                            if v.verdict == "counter-like"),
        "v_state": sorted(result.v_state),
        "v_non": sorted(result.v_non),
        "v_und": sorted(result.v_und),
    }
    if truth_set:
        out["truth"] = sorted(truth_set)
        out["matched"] = sorted(vstate & truth_set)
        out["missing"] = sorted(truth_set - vstate)
        out["extra"] = sorted(vstate - truth_set)
    return out
