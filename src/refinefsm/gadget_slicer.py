"""Depth-bounded statement slicing ("gadgets") over vendored Python sources.

The audit context of the FULL system shows, per anchor function, only the
statements the audit decision can depend on: protocol decision sites (branch
heads that test persistent attributes), persistent-state writes, emitter
calls and raises (the "seeds"), plus their intra-procedural data provenance
(transitive backward def-use closure - functions are small) and control
context to ``kc`` nesting levels (level by level).

``kd`` bounds the CALL-CHAIN depth (the paper's Section 5.5 semantics: a
fixed slicing depth cannot fit every call chain): kd=1 is the anchor
function alone; kd>=2 additionally attaches the gadget of every same-file
``self.<method>`` the current gadget calls, recursively, one call level per
kd. kd saturates at the call graph's depth. Elided line runs stay visible
as ``# ... elided (L<a>-L<b>)`` markers so the auditor sees honest gaps,
not a seamless fake excerpt.

v13 ablations consume the same slicer: ``forward_only`` keeps the seeds'
forward region (statements that USE what a seed defines) WITHOUT the
backward provenance; the whole-function and rag-context variants replace
this slicing entirely (full function body / retrieved chunks - see pipeline
``_implementation_anchor_slices``). Section 5.1 defaults kd=3, kc=2;
Section 5.5 scans kd in {1,2,3,5,8} (kc fixed) and kc in {1,2,4} (kd fixed).
"""

from __future__ import annotations

import ast
import os
from typing import Dict, List, Optional, Set, Tuple

DEFAULT_KD = 3
DEFAULT_KC = 2

_HEAD_KINDS = {ast.If: "if", ast.While: "while", ast.For: "for",
               ast.AsyncFor: "for", ast.Try: "try", ast.With: "with",
               ast.AsyncWith: "with"}


class _Unit:
    """One statement unit: a simple statement, or the HEADER of a compound
    statement (``if``/``elif``/``while``/``for`` head lines only - the body
    statements are units of their own, nested under it)."""

    __slots__ = ("node", "kind", "is_head", "defs", "uses", "parents")

    def __init__(self, node: ast.stmt, kind: str, is_head: bool,
                 parents: List["_Unit"]) -> None:
        self.node = node
        self.kind = kind
        self.is_head = is_head
        self.defs: Set[str] = set()
        self.uses: Set[str] = set()
        self.parents = list(parents)


def _dotted(node: ast.expr) -> Optional[str]:
    """Full dotted name of an attribute chain rooted at ``self`` (leading
    ``self.`` stripped) or a plain Name; None otherwise. A subscript ANYWHERE
    in the chain truncates to the chain root before it (``self.buf[k]`` ->
    ``buf``) - per-key buffers are one variable (backlog 3.2 convention)."""
    root: Optional[str] = None
    parts: List[str] = []
    cur = node
    truncated = False
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Subscript):
        truncated = True
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        root = ".".join(reversed(parts))
    if root is None:
        return None
    if root.startswith("self."):
        root = root[len("self."):]
    return root.split(".")[0] if truncated else root


def _is_self_rooted(node: ast.expr) -> bool:
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return isinstance(cur, ast.Name) and cur.id == "self"


def _collect_expr(expr: Optional[ast.expr], defs: Set[str], uses: Set[str]) -> None:
    """Defs/uses of one expression: Store/AugStore contexts define, loads use.
    Dotted chains count as their full path; subscript chains use the root."""
    if expr is None:
        return
    for node in ast.walk(expr):
        if isinstance(node, ast.Attribute):
            dotted = _dotted(node)
            if dotted is None:
                continue
            if node.ctx.__class__.__name__ in ("Store", "AugStore"):
                defs.add(dotted)
            else:
                uses.add(dotted)
        elif isinstance(node, ast.Subscript):
            base = _dotted(node.value)
            if base is not None:
                if node.ctx.__class__.__name__ in ("Store", "AugStore"):
                    defs.add(base)
                else:
                    uses.add(base)
        elif isinstance(node, ast.Name):
            if node.ctx.__class__.__name__ in ("Store", "AugStore"):
                defs.add(node.id)
            else:
                uses.add(node.id)


def _collect_stmt(stmt: ast.stmt, defs: Set[str], uses: Set[str]) -> None:
    """Defs/uses of one SIMPLE statement (compound headers use their test
    only, handled by the walker). AugAssign targets define AND use
    (read-modify-write); Assign targets define."""
    if isinstance(stmt, ast.Assign):
        for t in stmt.targets:
            _collect_expr(t, defs, uses)
        _collect_expr(stmt.value, defs, uses)
    elif isinstance(stmt, ast.AnnAssign):
        _collect_expr(stmt.target, defs, uses)
        _collect_expr(stmt.value, defs, uses)
    elif isinstance(stmt, ast.AugAssign):
        before = set(defs), set(uses)
        _collect_expr(stmt.target, defs, uses)
        # target is read then written
        uses |= set(defs) - before[0]
        _collect_expr(stmt.value, defs, uses)
    elif isinstance(stmt, ast.Raise):
        _collect_expr(stmt.exc, defs, uses)
        _collect_expr(stmt.cause, defs, uses)
    elif isinstance(stmt, ast.Return):
        _collect_expr(stmt.value, defs, uses)
    elif isinstance(stmt, ast.Expr):
        _collect_expr(stmt.value, defs, uses)
    elif isinstance(stmt, ast.Assert):
        _collect_expr(stmt.test, defs, uses)
    elif isinstance(stmt, ast.Delete):
        for t in stmt.targets:
            _collect_expr(t, defs, uses)
    # Import/Pass/Global/Nonlocal/Break/Continue: no protocol names


def _emitter_call(expr: Optional[ast.expr], prefixes: Tuple[str, ...]) -> bool:
    if expr is None or not prefixes:
        return False
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) \
                and node.func.value.id == "self" \
                and node.func.attr.startswith(prefixes):
            return True
    return False


class _FunctionUnits:
    """All statement units of one function with def-use facts and parent
    links, plus the seed set (protocol-visible statements)."""

    def __init__(self, node: ast.FunctionDef, prefixes: Tuple[str, ...]) -> None:
        self.node = node
        self.units: List[_Unit] = []
        self.seeds: Set[int] = set()
        self._walk(node.body, [])
        for i, u in enumerate(self.units):
            if self._is_seed(u, prefixes):
                self.seeds.add(i)

    # -- walker ---------------------------------------------------------------

    def _walk(self, body: List[ast.stmt], stack: List[_Unit]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                continue  # nested defs: out of gadget scope
            head_type = _HEAD_KINDS.get(type(stmt))
            if head_type is not None:
                u = _Unit(stmt, head_type, is_head=True, parents=stack)
                _collect_expr(getattr(stmt, "test", None), u.defs, u.uses)
                # try/with headers: the resource/handler names they bind
                if isinstance(stmt, ast.Try):
                    for h in stmt.handlers:
                        _collect_expr(h.type, u.defs, u.uses)
                if isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _collect_expr(item.context_expr, u.defs, u.uses)
                        if item.optional_vars is not None:
                            _collect_expr(item.optional_vars, u.defs, u.uses)
                self.units.append(u)
                inner = stack + [u]
                if isinstance(stmt, ast.If):
                    self._walk(stmt.body, inner)
                    self._walk(stmt.orelse, inner)
                elif isinstance(stmt, ast.Try):
                    self._walk(stmt.body, inner)
                    for h in stmt.handlers:
                        self._walk(h.body, inner)
                    self._walk(stmt.orelse, inner)
                    self._walk(stmt.finalbody, inner)
                else:
                    self._walk(getattr(stmt, "body", []), inner)
                    self._walk(getattr(stmt, "orelse", []), inner)
                continue
            u = _Unit(stmt, "simple", is_head=False, parents=stack)
            _collect_stmt(stmt, u.defs, u.uses)
            self.units.append(u)

    # -- seeds ------------------------------------------------------------------

    def _is_seed(self, u: _Unit, prefixes: Tuple[str, ...]) -> bool:
        """Protocol-visible statements: persistent writes, emitter calls,
        raises; branch heads that test a persistent (self-rooted) attribute."""
        node = u.node
        if isinstance(node, ast.Raise):
            return True
        if u.is_head:
            test = getattr(node, "test", None)
            if test is None:
                return False
            return any(isinstance(n, ast.Attribute) and _is_self_rooted(n)
                       for n in ast.walk(test))
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = ([node.target] if isinstance(node, ast.AugAssign)
                       else ([node.target] if isinstance(node, ast.AnnAssign)
                             else list(node.targets)))
            for t in targets:
                # persistent-state write: plain/dotted attribute store OR a
                # self-rooted SUBSCRIPT store (``self.buf[k] = v`` - the
                # backlog 3.2 per-key abstraction is still protocol state)
                if isinstance(t, ast.Attribute) and _is_self_rooted(t):
                    return True
                if isinstance(t, ast.Subscript):
                    base = t.value
                    if isinstance(base, ast.Attribute) and _is_self_rooted(base):
                        return True
        expr = None
        if isinstance(node, ast.Expr):
            expr = node.value
        elif isinstance(node, ast.Return):
            expr = node.value
        return _emitter_call(expr, prefixes)


def _unit_span(u: _Unit) -> Tuple[int, int]:
    """Line span of a unit: compound headers cover their head lines only
    (statement start to the line before the first body statement)."""
    node = u.node
    if u.is_head:
        body = getattr(node, "body", None)
        if isinstance(node, ast.Try) and node.handlers:
            first = min([node.body[0].lineno if node.body else node.lineno,
                         node.handlers[0].lineno])
            return node.lineno, first - 1
        if body:
            return node.lineno, body[0].lineno - 1
    return node.lineno, node.end_lineno or node.lineno


# module-level memo keyed by (path, mtime, size): the pipeline asks for the
# same anchors every audit round; re-parsing vendored files per round is
# pure waste. prefixes are part of the key (they change the seed set).
_PARSE_MEMO: Dict[Tuple, Dict[str, _FunctionUnits]] = {}


def _parse_functions(path: str, prefixes: Tuple[str, ...]) -> Dict[str, _FunctionUnits]:
    try:
        stat = os.stat(path)
        key = (path, stat.st_mtime_ns, stat.st_size, prefixes)
    except OSError:
        return {}
    cached = _PARSE_MEMO.get(key)
    if cached is not None:
        return cached
    out: Dict[str, _FunctionUnits] = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
    except (OSError, SyntaxError, ValueError):
        _PARSE_MEMO[key] = out
        return out
    for top in tree.body:
        if isinstance(top, ast.ClassDef):
            for sub in top.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{top.name}.{sub.name}"] = _FunctionUnits(sub, prefixes)
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[top.name] = _FunctionUnits(top, prefixes)
    _PARSE_MEMO[key] = out
    return out


def _control_closure(included: Set[int], units: _FunctionUnits, kc: int) -> None:
    """Add enclosing head units level by level: round 1 adds the immediate
    enclosing head of every included unit, round 2 the grandparent, ... -
    so kc bounds how much control context the gadget carries (adding all
    ancestors at once would make kc meaningless). ``parents`` is
    outermost-first, hence the negative index."""
    by_id = {id(u): i for i, u in enumerate(units.units)}
    for level in range(1, max(0, int(kc)) + 1):
        frontier: Set[int] = set()
        for i in list(included):
            parents = units.units[i].parents
            if level <= len(parents):
                head = parents[len(parents) - level]
                j = by_id.get(id(head))
                if j is not None and j not in included:
                    included.add(j)
                    frontier.add(j)
        if not frontier:
            break


def _callee_names(u: _Unit) -> Set[str]:
    """``self.<method>`` attribute names invoked by one unit's expressions.
    Included heads additionally contribute the calls in their DIRECT body
    statements (the ``if cond: self.do_x()`` one-liner pattern) - a void
    call defines nothing, so backward closure alone would elide it and the
    callee would never be discovered."""
    out: Set[str] = set()
    node = u.node
    exprs: List[ast.expr] = []
    if isinstance(node, ast.Assign):
        exprs.append(node.value)
    elif isinstance(node, ast.AugAssign):
        exprs.append(node.value)
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        exprs.append(node.value)
    elif isinstance(node, ast.Return) and node.value is not None:
        exprs.append(node.value)
    elif isinstance(node, ast.Expr):
        exprs.append(node.value)
    elif isinstance(node, ast.Raise):
        exprs.extend(x for x in (node.exc, node.cause) if x is not None)
    if u.is_head:
        test = getattr(node, "test", None)
        if test is not None:
            exprs.append(test)
        for s in getattr(node, "body", []) or []:
            if isinstance(s, (ast.If, ast.While, ast.For, ast.AsyncFor,
                              ast.Try, ast.With, ast.AsyncWith,
                              ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)):
                continue  # nested compounds belong to their own units
            exprs.extend(
                x for x in (
                    [s.value] if isinstance(s, ast.Expr) else
                    [s.value] if isinstance(s, (ast.Assign, ast.AugAssign)) else
                    [s.value] if isinstance(s, ast.Return) and s.value else
                    [s.test] if isinstance(s, ast.Assert) else []) if x is not None)
    for e in exprs:
        for n in ast.walk(e):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and isinstance(n.func.value, ast.Name) \
                    and n.func.value.id == "self":
                out.add(n.func.attr)
    return out


def _resolve_callee(funcs: Dict[str, _FunctionUnits], caller: str,
                    attr: str) -> Optional[str]:
    """Same-class method first (``RecordLayer.recvRecord`` calling
    ``self._decryptAndUnseal`` -> ``RecordLayer._decryptAndUnseal``); a bare
    unique method name across classes otherwise; ambiguous/absent -> None."""
    cls = caller.partition(".")[0]
    if f"{cls}.{attr}" in funcs:
        return f"{cls}.{attr}"
    matches = [q for q in funcs if q.partition(".")[2] == attr]
    return matches[0] if len(matches) == 1 else None


def _included_units(units: _FunctionUnits, kc: int, forward_only: bool) -> Set[int]:
    """Seeds + transitive intra-procedural data closure (backward provenance,
    or the forward region under forward_only - functions are small, the
    intra closure is not depth-limited; kd bounds the CALL chain) + control
    context to kc levels."""
    definers: Dict[str, List[int]] = {}
    users: Dict[str, List[int]] = {}
    for i, u in enumerate(units.units):
        for d in u.defs:
            definers.setdefault(d, []).append(i)
        for r in u.uses:
            users.setdefault(r, []).append(i)
    included: Set[int] = set(units.seeds)
    frontier = set(included)
    while frontier:
        nxt: Set[int] = set()
        for i in frontier:
            u = units.units[i]
            if forward_only:
                for n in u.defs:
                    for j in users.get(n, []):
                        if j != i and j not in included:
                            included.add(j)
                            nxt.add(j)
            else:
                for n in u.uses:
                    for j in definers.get(n, []):
                        if j != i and j not in included:
                            included.add(j)
                            nxt.add(j)
        frontier = nxt
    _control_closure(included, units, kc)
    return included


def _render_function(units: _FunctionUnits, included: Set[int],
                     lines: List[str], kd: int, kc: int) -> Tuple[str, int]:
    """One function's included lines with elision markers; returns
    (text, kept_line_count)."""
    line_start = units.node.lineno
    line_end = units.node.end_lineno or units.node.lineno
    included_lines: Set[int] = set()
    for i in included:
        s, e = _unit_span(units.units[i])
        included_lines.update(range(s, e + 1))
    included_lines.add(line_start)  # the ``def`` line (anchor identity)
    out_lines: List[str] = []
    kept_in_span = [ln for ln in sorted(included_lines)
                    if line_start <= ln <= line_end]
    prev = line_start - 1
    for ln in kept_in_span:
        if ln - prev > 1:
            nxt_indent = (lines[ln - 1][: len(lines[ln - 1]) - len(
                lines[ln - 1].lstrip())]) if ln - 1 < len(lines) else ""
            out_lines.append(f"{nxt_indent}# ... elided (L{prev + 1}-L{ln - 1}, "
                             f"kd={kd} kc={kc} gadget slice)")
        out_lines.append(lines[ln - 1] if ln - 1 < len(lines) else "")
        prev = ln
    if line_end > prev:
        out_lines.append(f"# ... elided (L{prev + 1}-L{line_end}, kd={kd} kc={kc} "
                         f"gadget slice)")
    return "\n".join(out_lines), len(kept_in_span)


def gadget_slice(path: str, qualname: str,
                 kd: int = DEFAULT_KD, kc: int = DEFAULT_KC,
                 forward_only: bool = False,
                 emitter_prefixes: Tuple[str, ...] = ()) -> Optional[dict]:
    """Depth-bounded slice of one anchor function and (to kd call-chain
    levels) its same-file callees. Returns None when the anchor is not
    found; ``gadget_lines``/``elided_lines``/``blocks`` feed the Section 5.5
    depth-sensitivity table (gadget LOC, number of gadgets, slicing cost)."""
    funcs = _parse_functions(path, emitter_prefixes)
    units = funcs.get(qualname)
    if units is None or not units.units:
        return None
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    # BFS over the call chain, one call level per kd; each function's gadget
    # is computed once (a shared callee sliced at depth 2 is not re-sliced
    # at depth 3 - the deeper tree already contains it)
    blocks: List[dict] = []
    visited: Set[str] = {qualname}
    included = _included_units(units, kc, forward_only)
    text, kept = _render_function(units, included, lines, kd, kc)
    blocks.append({"function": qualname, "depth": 1, "gadget_lines": kept,
                   "text": text, "included": included, "units": units})
    frontier = [(qualname, units, included)]
    for depth in range(2, max(1, int(kd)) + 1):
        nxt: List[Tuple[str, _FunctionUnits, Set[int]]] = []
        for caller, cunits, cincl in frontier:
            for i in cincl:
                for attr in _callee_names(cunits.units[i]):
                    callee = _resolve_callee(funcs, caller, attr)
                    if callee is None or callee in visited:
                        continue
                    visited.add(callee)
                    cunits2 = funcs[callee]
                    cincl2 = _included_units(cunits2, kc, forward_only)
                    ctext, ckept = _render_function(cunits2, cincl2, lines,
                                                    kd, kc)
                    blocks.append({"function": callee, "depth": depth,
                                   "gadget_lines": ckept, "text": ctext,
                                   "included": cincl2, "units": cunits2})
                    nxt.append((callee, cunits2, cincl2))
        frontier = nxt
        if not frontier:
            break

    gadget_lines = sum(b["gadget_lines"] for b in blocks)
    anchor = blocks[0]
    texts = [anchor["text"]]
    for b in blocks[1:]:
        texts.append(f"# ===== callee gadget: {b['function']} "
                     f"(call depth {b['depth']}, kd={kd}) =====")
        texts.append(b["text"])
    return {
        "text": "\n".join(texts),
        "line_start": anchor["units"].node.lineno,
        "line_end": anchor["units"].node.end_lineno or anchor["units"].node.lineno,
        "gadget_lines": gadget_lines,
        "elided_lines": sum(
            (b["units"].node.end_lineno or b["units"].node.lineno)
            - b["units"].node.lineno + 1 - b["gadget_lines"] for b in blocks),
        "n_gadgets": len(blocks),
        "blocks": [{"function": b["function"], "depth": b["depth"],
                    "gadget_lines": b["gadget_lines"]} for b in blocks],
        "kd": kd, "kc": kc, "forward_only": forward_only,
    }
