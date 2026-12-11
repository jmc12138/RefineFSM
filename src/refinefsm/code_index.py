"""Source code indexing (doc stage 2, module 7.1 CodeIndexer).

Produces, for a bounded call range around the protocol entry: the call graph,
per-function branch structure (conditions, nesting), persistent-variable
read/write sites, return sites and calls. Incomplete analyses are marked
explicitly (``complete=False``) rather than silently approximated.

The default implementation indexes Python sources with the stdlib ``ast``
module. Real C targets should be plugged in through the Joern / tree-sitter
adapters (interface documented, not fabricated here) - the framework does not
build its own C frontend (doc 7.1: 复用 Joern、LLVM/Clang 或 tree-sitter).
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class BranchSite:
    """One ``if``/``elif``/``else`` branch with its condition stack (outermost
    first).

    ``condition`` is the branch's own test; ``enclosing`` are the tests of all
    enclosing ifs plus negated tests of earlier sibling branches that swallow
    all paths (fallthrough analysis). Dispatch branches (on an input carrier
    such as ``ctype``) are marked so the model builder can lift them to input
    events.
    """

    line: int
    condition: str
    enclosing: List[str] = field(default_factory=list)
    dispatch_var: str = ""  # local input-carrier name if this is a dispatch branch
    body_writes: List[str] = field(default_factory=list)  # persistent vars written in branch (incl. nested)
    body_reads: List[str] = field(default_factory=list)
    body_calls: List[str] = field(default_factory=list)
    body_returns: List[str] = field(default_factory=list)  # rendered return values
    body_lines: Tuple[int, int] = (0, 0)
    output_calls: List[str] = field(default_factory=list)  # response emitters anywhere in branch
    direct_outputs: List[str] = field(default_factory=list)  # emitters in non-nested-if statements only
    direct_calls: List[str] = field(default_factory=list)  # self.<fn>(...) calls in non-nested-if statements
    direct_guard_conds: List[str] = field(default_factory=list)  # negated sibling tests guarding the direct statements
    fallthrough_uncertain: bool = False  # a nested if does not swallow all paths
    updates: List[Tuple[str, str, object]] = field(default_factory=list)  # (var, set|add, literal value)


@dataclass
class FunctionInfo:
    name: str
    file: str  # on-disk path (for reading the source)
    line_start: int
    line_end: int
    params: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    branches: List[BranchSite] = field(default_factory=list)
    var_writes: List[str] = field(default_factory=list)
    var_reads: List[str] = field(default_factory=list)
    return_sites: List[Tuple[int, str]] = field(default_factory=list)
    direct_updates: List[Tuple[str, str, object]] = field(default_factory=list)
    constants: Dict[str, object] = field(default_factory=dict)
    # branch sites found inside loop bodies (backlog 3.1): lifted like any
    # other branch, but the loop condition stays OUT of the guard stack -
    # the model builder discloses this over-approximation per function
    loop_branch_lines: List[int] = field(default_factory=list)
    # root names of self-rooted subscript stores (backlog 3.2): per-key
    # buffers abstracted to one variable - disclosed by the model builder
    subscript_writes: List[str] = field(default_factory=list)
    # int-domain evidence (backlog 3.3): literals a name is compared against
    # ("self.epoch <= 3" -> ("epoch", "LtE", 3); rhs-flipped comparisons
    # re-recorded in left form) and augmented-assign int steps
    # ("self.kex_attempts += 1" -> {"kex_attempts": [1]})
    compare_bounds: List[Tuple[str, str, object]] = field(default_factory=list)
    int_steps: Dict[str, List[int]] = field(default_factory=dict)
    analysis_complete: bool = True
    canon_file: str = ""  # environment-independent canonical path (identity)


class CodeIndex:
    """Indexed module(s) around one protocol entry point."""

    def __init__(self) -> None:
        self.functions: Dict[str, FunctionInfo] = {}
        self.call_graph: Dict[str, List[str]] = {}
        self.module_constants: Dict[str, object] = {}
        # constants referenced THROUGH module-level imports (one hop into the
        # same source tree, vendored-copy-first), keyed by the dotted local
        # reference (``ContentType.application_data`` -> 23); plus the import
        # specs that could NOT be folded (disclosed by the pipeline)
        self.import_constants: Dict[str, object] = {}
        self.unresolved_imports: List[str] = []
        self.scope_limited: bool = False  # True when only entry-nearby range indexed

    def callers(self, fn: str) -> List[str]:
        return [caller for caller, callees in self.call_graph.items() if fn in callees]

    def entry_scope(self, entry: str, depth: int = 2) -> Dict[str, List[str]]:
        """Bounded call range around ``entry`` (doc stage 2: 第一版只分析协议
        入口附近的有限调用范围)."""
        seen: Dict[str, List[str]] = {}

        def walk(fn: str, d: int) -> None:
            if fn in seen or d < 0:
                return
            callees = self.call_graph.get(fn, [])
            seen[fn] = callees
            for c in callees:
                walk(c, d - 1)

        walk(entry, depth)
        return seen


class PythonCodeIndexer:
    """Index a Python source file with :mod:`ast` (demo language backend).

    ``emitter_prefixes`` names the method prefixes that count as protocol
    output emitters (``self.send_*`` / ``self.reject_*`` ...). It used to be
    hardcoded here; it is target vocabulary, so it comes from the target
    config now and defaults to the demo target's set.
    """

    DEFAULT_EMITTER_PREFIXES = (
        "reject", "ignore", "send", "process", "accept", "key_", "close", "emit",
    )

    def __init__(self, emitter_prefixes=None) -> None:
        self.emitter_prefixes = tuple(
            emitter_prefixes if emitter_prefixes is not None
            else self.DEFAULT_EMITTER_PREFIXES
        )

    # -- public API ---------------------------------------------------------

    def index_file(self, path: str, scope_entry: Optional[str] = None, scope_depth: int = 2,
                   canon_path: Optional[str] = None) -> CodeIndex:
        """Index ``path``. ``canon_path`` is the environment-independent
        canonical path stored as ``FunctionInfo.canon_file`` — identity-bearing
        strings (source locations, snapshot hashes) must use it so the same
        commit hashes identically regardless of where the checkout lives."""
        with open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        index = CodeIndex()
        module_consts = self._module_constants(tree)
        index.module_constants = dict(module_consts)
        # constants referenced through imports of the same source tree fold
        # into the same substitution pool (dotted keys)
        import_consts, unresolved = self._import_constants(
            tree, os.path.dirname(path) or ".")
        index.import_constants = dict(import_consts)
        index.unresolved_imports = unresolved
        consts = {**module_consts, **import_consts}

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                info = self._index_function(node, path, consts, canon_path)
                index.functions[info.name] = info
            elif isinstance(node, ast.ClassDef):
                # single-assignment instance attributes with foldable
                # initializers are class CONSTANTS (``self.unfragmentedDataTypes
                # = (ContentType.application_data, ...)``); attributes assigned
                # at more than one site are protocol state, not constants, and
                # stay unsubstituted. Keys are self-prefixed so _render
                # substitutes ``self.NAME`` BEFORE the ``self.`` strip (a
                # same-named local never collides; a deeper chain self.X.y
                # never partially matches) and _fold resolves the raw chain.
                inst = self._class_constants(node, consts)
                fn_consts = {**consts, **{f"self.{k}": v for k, v in inst.items()}}
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        info = self._index_function(sub, path, fn_consts, canon_path)
                        index.functions[info.name] = info

        index.call_graph = {
            name: [
                (c.split(".", 1)[1] if c.startswith("self.") else c)
                for c in info.calls
                if (c.split(".", 1)[1] if c.startswith("self.") else c) in index.functions
            ]
            for name, info in index.functions.items()
        }

        if scope_entry is not None and scope_entry in index.functions:
            keep = set(index.entry_scope(scope_entry, scope_depth))
            # __init__ holds the initial values of persistent variables; keep
            # it so the builder can infer types (object lifecycle, not a call
            # edge from the entry).
            if "__init__" in index.functions:
                keep.add("__init__")
            for name in list(index.functions):
                if name not in keep:
                    index.functions.pop(name)
                    index.call_graph.pop(name, None)
            index.scope_limited = True
        return index

    # -- internals -----------------------------------------------------------

    @staticmethod
    def _module_constants(tree: ast.Module) -> Dict[str, object]:
        consts: Dict[str, object] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    consts[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    continue
        return consts

    def _import_constants(self, tree: ast.Module, src_dir: str):
        """Resolve constants referenced THROUGH module-level imports, one hop
        into the same source tree (vendored-copy-first for absolute imports:
        ``src_dir`` beats any site-packages install, mirroring the harnesses'
        own sys.path discipline). ``from M import N`` folds N either as a
        module constant or as a class with literal class attributes
        (``ContentType.application_data`` -> key ``ContentType.
        application_data``); ``import a.b`` folds under the dotted local
        root. Dunder names never fold (never referenced in conditions).
        Only RELATIVE imports that fail to resolve are reported unresolved —
        an absolute import that misses ``src_dir`` is a stdlib/site-packages
        dependency, not an analysis gap. The imported module's OWN imports
        are not chased (single hop); class attributes referencing class
        siblings or calls stay unfoldable and are simply absent."""
        consts: Dict[str, object] = {}
        unresolved: List[str] = []
        file_cache: Dict[str, Tuple[Dict[str, object], Dict[str, Dict[str, object]]]] = {}

        def file_constants(fpath: str):
            if fpath not in file_cache:
                try:
                    with open(fpath, "r", encoding="utf-8") as fh:
                        itree = ast.parse(fh.read(), filename=fpath)
                except (OSError, SyntaxError, ValueError):
                    file_cache[fpath] = ({}, {})
                else:
                    imod = {k: v for k, v in self._module_constants(itree).items()
                            if not k.startswith("__")}
                    classes: Dict[str, Dict[str, object]] = {}
                    for n in itree.body:
                        if not isinstance(n, ast.ClassDef):
                            continue
                        attrs: Dict[str, object] = {}
                        for s in n.body:
                            if (isinstance(s, ast.Assign) and len(s.targets) == 1
                                    and isinstance(s.targets[0], ast.Name)):
                                target, value = s.targets[0].id, s.value
                            elif (isinstance(s, ast.AnnAssign) and s.value is not None
                                  and isinstance(s.target, ast.Name)):
                                target, value = s.target.id, s.value
                            else:
                                continue
                            if target.startswith("__"):
                                continue
                            try:
                                attrs[target] = ast.literal_eval(_fold(value, imod))
                            except (ValueError, SyntaxError):
                                pass
                        classes[n.name] = attrs
                    file_cache[fpath] = (imod, classes)
            return file_cache[fpath]

        def resolve(module: str, level: int) -> Optional[str]:
            parts = module.split(".") if module else []
            base = src_dir
            for _ in range(max(0, level - 1)):
                base = os.path.dirname(base)
            roots = []
            if parts:
                if level == 0:
                    roots.append(os.path.join(src_dir, *parts))  # vendored first
                roots.append(os.path.join(base, *parts))
            else:
                roots.append(base)  # ``from . import x``: the package itself
            for d in roots:
                f = d + ".py"
                if os.path.isfile(f):
                    return f
                f = os.path.join(d, "__init__.py")
                if os.path.isfile(f):
                    return f
            return None

        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                spec = f"from {'.' * node.level}{node.module or ''}"
                if any(a.name == "*" for a in node.names):
                    if node.level:
                        unresolved.append(f"{spec} import *")
                    continue
                fpath = resolve(node.module or "", node.level)
                if fpath is None:
                    if node.level:  # relative = guaranteed in-tree
                        unresolved.append(f"{spec} import ...")
                    continue
                imod, classes = file_constants(fpath)
                for alias in node.names:
                    local = alias.asname or alias.name
                    if alias.name in imod:
                        consts[local] = imod[alias.name]
                    elif alias.name in classes:
                        for attr, val in classes[alias.name].items():
                            consts[f"{local}.{attr}"] = val
                    else:
                        unresolved.append(f"{spec} import {alias.name} "
                                          "(not a foldable constant)")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    fpath = resolve(alias.name, 0)
                    if fpath is None:
                        continue  # stdlib / site-packages: out of scope
                    imod, classes = file_constants(fpath)
                    local = alias.asname or alias.name
                    for name, val in imod.items():
                        consts[f"{local}.{name}"] = val
                    for cname, attrs in classes.items():
                        for attr, val in attrs.items():
                            consts[f"{local}.{cname}.{attr}"] = val
        return consts, unresolved

    def _class_constants(self, cls: ast.ClassDef,
                         consts: Dict[str, object]) -> Dict[str, object]:
        """Single-assignment instance attributes with foldable initializers
        are class constants. Attributes assigned at MORE than one site
        (AugAssign included, anywhere in the class body) are protocol state —
        substituting them would corrupt guards on model variables, so they
        stay unresolved names. Assigns inside nested functions/classes are
        out of scope."""
        sites: Dict[str, ast.expr] = {}
        multi: set = set()

        def iter_stmts(node):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.Lambda, ast.ClassDef)):
                    continue
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # ENTER method bodies (the assign sites live there) but
                    # not their nested defs
                    yield from iter_stmts(child)
                    continue
                yield child
                yield from iter_stmts(child)

        for stmt in iter_stmts(cls):
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Attribute)
                    and _is_self_chain(stmt.targets[0])):
                name = _dotted_name(stmt.targets[0])
                if name in sites:
                    multi.add(name)
                    del sites[name]
                elif name not in multi:
                    sites[name] = stmt.value
            elif (isinstance(stmt, ast.AugAssign)
                  and isinstance(stmt.target, ast.Attribute)
                  and _is_self_chain(stmt.target)):
                name = _dotted_name(stmt.target)
                multi.add(name)
                sites.pop(name, None)
        out: Dict[str, object] = {}
        for name, value in sites.items():
            try:
                out[name] = ast.literal_eval(_fold(value, consts))
            except (ValueError, SyntaxError):
                pass
        return out

    def _index_function(self, node: ast.FunctionDef, path: str, consts: Dict[str, object],
                        canon_path: Optional[str] = None) -> FunctionInfo:
        info = FunctionInfo(
            name=node.name,
            file=path,
            canon_file=canon_path or path,
            line_start=node.lineno,
            line_end=node.end_lineno or node.lineno,
            params=[a.arg for a in node.args.args],
        )
        # direct-level (non-nested-if) persistent updates, used when a plain
        # handler without dispatch branches is merged into a transition
        for stmt in node.body:
            if not isinstance(stmt, ast.If):
                info.direct_updates.extend(self._updates(stmt, consts))
        # folded initial values of persistent variables (from __init__)
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                t = stmt.targets[0]
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    try:
                        info.constants[t.attr] = ast.literal_eval(_fold(stmt.value, consts))
                    except (ValueError, SyntaxError):
                        pass
        self._walk_body(node.body, cond_stack=[], info=info, consts=consts)
        self._collect_int_facts(node, info)
        return info

    def _collect_int_facts(self, node: ast.FunctionDef, info: FunctionInfo) -> None:
        """Int-domain evidence for backlog 3.3, collected over the WHOLE
        function via ``ast.walk`` — these are domain hints, deliberately
        nesting-independent (unlike branches/updates, which carry path
        context). Names follow the write convention: self-rooted attributes
        via ``_dotted_name`` (``self.epoch`` -> ``epoch``), bare locals by
        their own name; bool literals are excluded (bool is an int subclass,
        but bools are typed by their own branch)."""
        def _name(e: ast.expr) -> Optional[str]:
            if isinstance(e, ast.Name):
                return e.id
            if isinstance(e, ast.Attribute) and _is_self_chain(e):
                return _dotted_name(e)
            return None

        def _int_const(e: ast.expr) -> Optional[int]:
            if isinstance(e, ast.Constant) and isinstance(e.value, int) \
                    and not isinstance(e.value, bool):
                return e.value
            return None

        # "3 < x" re-records as ("x", "Gt", 3): flip the operator when the
        # constant sits on the left
        flip = {"Lt": "Gt", "Gt": "Lt", "LtE": "GtE", "GtE": "LtE",
                "Eq": "Eq", "NotEq": "NotEq"}
        seen: set = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Compare):
                operands = [n.left] + n.comparators
                for left, op, right in zip(operands[:-1], n.ops, operands[1:]):
                    opname = type(op).__name__
                    lname, rname = _name(left), _name(right)
                    rval, lval = _int_const(right), _int_const(left)
                    if lname and rval is not None:
                        key = (lname, opname, rval)
                        if key not in seen:
                            seen.add(key)
                            info.compare_bounds.append(key)
                    elif rname and lval is not None:
                        key = (rname, flip.get(opname, opname), lval)
                        if key not in seen:
                            seen.add(key)
                            info.compare_bounds.append(key)
            elif isinstance(n, ast.AugAssign):
                nm = _name(n.target)
                if nm and isinstance(n.op, ast.Add):
                    step = _int_const(n.value)
                    if step is not None:
                        info.int_steps.setdefault(nm, []).append(step)

    # context trackers while walking a branch body
    def _walk_body(self, body: List[ast.stmt], cond_stack: List[ast.expr], info: FunctionInfo,
                   consts: Dict[str, object], in_loop: bool = False) -> None:
        swallow_guards: List[ast.expr] = []  # earlier sibling ifs that return on all paths
        for stmt in body:
            if isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                # real protocol loops (generators, buffers - vendored
                # MessageSocket.recvMessage dispatches inside ``while True``)
                # hide their branches from an if-only walker: recurse, with
                # the loop condition left OUT of the guard stack (branches
                # lifted from a loop body are disclosed per function)
                before = len(info.branches)
                self._walk_body(stmt.body, cond_stack, info, consts, in_loop=True)
                if stmt.orelse:
                    self._walk_body(stmt.orelse, cond_stack, info, consts, in_loop=True)
                if not in_loop and len(info.branches) > before:
                    info.loop_branch_lines.append(stmt.lineno)
                continue
            if isinstance(stmt, ast.If):
                cond_str = self._render(stmt.test, consts)
                branch = BranchSite(
                    line=stmt.lineno,
                    condition=cond_str,
                    enclosing=[self._render(c, consts) for c in cond_stack]
                    + [f"!({self._render(g, consts)})" for g in swallow_guards],
                )
                branch.dispatch_var = self._dispatch_var(stmt.test)
                inner_stack = cond_stack + [stmt.test]
                self._fill_facts(branch, stmt.body, info, consts)
                branch.body_lines = (stmt.lineno, stmt.end_lineno or stmt.lineno)
                info.branches.append(branch)
                self._walk_body(stmt.body, inner_stack, info, consts)
                if stmt.orelse:
                    else_branch = BranchSite(
                        line=stmt.lineno,
                        condition=f"!({cond_str})",
                        enclosing=[self._render(c, consts) for c in cond_stack]
                        + [f"!({self._render(g, consts)})" for g in swallow_guards],
                    )
                    self._fill_facts(else_branch, stmt.orelse, info, consts)
                    else_branch.body_lines = (
                        stmt.orelse[0].lineno,
                        stmt.orelse[-1].end_lineno or stmt.orelse[-1].lineno,
                    )
                    info.branches.append(else_branch)
                    neg = ast.UnaryOp(op=ast.Not(), operand=stmt.test)
                    self._walk_body(stmt.orelse, cond_stack + [neg], info, consts)
                if _swallows_all_paths(stmt):
                    swallow_guards.append(stmt.test)
                continue
            # non-if statement at this level
            info.var_writes.extend(self._writes(stmt))
            info.var_reads.extend(self._reads(stmt))
            info.calls.extend(self._calls(stmt))
            info.subscript_writes.extend(self._subscript_writes(stmt))
            if isinstance(stmt, ast.Return):
                info.return_sites.append(
                    (stmt.lineno, self._render(stmt.value, consts) if stmt.value else "None")
                )
        info.var_writes = sorted(set(info.var_writes))
        info.var_reads = sorted(set(info.var_reads))
        info.calls = sorted(set(info.calls))
        info.subscript_writes = sorted(set(info.subscript_writes))

    def _fill_facts(self, branch: BranchSite, body: List[ast.stmt], info: FunctionInfo,
                    consts: Dict[str, object]) -> None:
        """Fill body facts (whole branch, nested ifs included) plus the
        direct-level facts the model builder needs (non-nested-if statements)."""
        branch.body_writes = sorted(set(flatten(self._writes(s) for s in body)))
        branch.body_reads = sorted(set(flatten(self._reads(s) for s in body)))
        branch.body_calls = sorted(set(flatten(self._calls(s) for s in body)))
        branch.body_returns = [
            self._render(r.value, consts) if r.value is not None else "None"
            for r in _find_returns(body)
        ]
        branch.output_calls = sorted(
            {
                c.split(".", 1)[1]
                for c in branch.body_calls
                if c.startswith("self.")
                and c.split(".", 1)[1].startswith(self.emitter_prefixes)
            }
        )
        direct = [s for s in body if not isinstance(s, ast.If)]
        branch.direct_outputs = sorted(
            {
                c.split(".", 1)[1]
                for c in flatten(self._calls(s) for s in direct)
                if c.startswith("self.")
                and c.split(".", 1)[1].startswith(self.emitter_prefixes)
            }
        )
        branch.direct_calls = [
            c for c in flatten(self._calls(s) for s in direct) if c.startswith("self.")
        ]
        # conditions guarding the direct (fallthrough) statements: nested ifs
        # before them that return on every path contribute negated tests
        swallow: List[ast.expr] = []
        for s in body:
            if isinstance(s, ast.If):
                if _swallows_all_paths(s):
                    swallow.append(s.test)
                else:
                    branch.fallthrough_uncertain = True
        branch.direct_guard_conds = [f"!({self._render(g, consts)})" for g in swallow]
        for s in body:
            branch.updates.extend(self._updates(s, consts))

    def _updates(self, stmt: ast.stmt, consts: Dict[str, object]) -> List[Tuple[str, str, object]]:
        """Extract constant-valued persistent variable updates:
        ``self.X = lit`` -> (X, "set", lit); ``self.X += lit`` -> (X, "add", lit).
        Module constants on the right-hand side are folded first. Since
        backlog 3.2 dotted stores count too (``self.sock.version = 4`` ->
        ("sock.version", "set", 4)); SUBSCRIPT stores carry no foldable
        value (per-key buffers - ``self.buffers[k] += data``) and stay
        update-silent by design: the write is visible through
        ``var_writes``/``subscript_writes``, only the literal update value
        is not fabricated."""
        out: List[Tuple[str, str, object]] = []
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.If)):
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                t = node.targets[0]
                if isinstance(t, ast.Attribute) and _is_self_chain(t):
                    try:
                        out.append((_dotted_name(t), "set", ast.literal_eval(_fold(node.value, consts))))
                    except (ValueError, SyntaxError):
                        pass
            elif isinstance(node, ast.AugAssign):
                t = node.target
                if isinstance(t, ast.Attribute) and _is_self_chain(t):
                    if isinstance(node.op, ast.Add):
                        try:
                            out.append((_dotted_name(t), "add", ast.literal_eval(_fold(node.value, consts))))
                        except (ValueError, SyntaxError):
                            pass
        return out

    @staticmethod
    def _dispatch_var(test: ast.expr) -> str:
        """If the test compares a plain or dotted name against constants,
        return the name (the input carrier, e.g. ``ctype`` or, since backlog
        3.1, the attribute carrier ``header.type`` / ``self.sock.version``
        rendered as ``sock.version``)."""
        target = test
        if isinstance(target, ast.UnaryOp) and isinstance(target.op, ast.Not):
            return ""
        if isinstance(target, ast.Compare) and isinstance(target.left, ast.Name):
            return target.left.id
        if isinstance(target, ast.Compare) and isinstance(target.left, ast.Attribute):
            return _dotted_name(target.left)
        return ""

    def _render(self, expr: Optional[ast.expr], consts: Dict[str, object]) -> str:
        if expr is None:
            return ""
        try:
            text = ast.unparse(expr)
        except Exception:  # pragma: no cover
            text = "?"
        # substitute constants for readability: CT_APPDATA -> 32, dotted
        # imported/class constants, then self-prefixed single-assignment
        # instance constants (BEFORE the self-strip, so a same-named local
        # never collides and a deeper chain never partially matches)
        for name, value in consts.items():
            text = _substitute_name(text, name, repr(value), deep="." in name)
        # normalize self.X -> X
        text = text.replace("self.", "")
        return text

    def _writes(self, stmt: ast.stmt) -> List[str]:
        """Persistent-state writes. Plain ``self.X = ...`` and (3.1/3.2)
        dotted stores ``self.X.Y = ...`` record the dotted path; SUBSCRIPT
        stores ``self.buffers[k] += data`` record the root attribute only —
        the per-key buffer is abstracted to one variable (disclosed by the
        model builder via ``subscript_writes``)."""
        out = []
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Attribute) and _is_self_chain(node):
                ctx = node.ctx.__class__.__name__
                if ctx in ("Store", "AugStore"):
                    out.append(_dotted_name(node))
            elif isinstance(node, ast.Subscript):
                ctx = node.ctx.__class__.__name__
                if ctx in ("Store", "AugStore") and _is_self_chain(node.value):
                    out.append(_dotted_name(node.value))
        return out

    def _subscript_writes(self, stmt: ast.stmt) -> List[str]:
        """Root names of self-rooted subscript stores in ``stmt`` (backlog
        3.2): ``self.buffers[msg_type] += data`` -> ["buffers"]. Kept
        separate from ``_writes`` so the model builder can disclose WHICH
        variables are per-key abstractions without changing write facts."""
        out = []
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Subscript):
                ctx = node.ctx.__class__.__name__
                if ctx in ("Store", "AugStore") and _is_self_chain(node.value):
                    out.append(_dotted_name(node.value))
        return out

    def _reads(self, stmt: ast.stmt) -> List[str]:
        out = []
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
                if node.ctx.__class__.__name__ in ("Load", "Del"):
                    out.append(node.attr)
        return out

    def _calls(self, stmt: ast.stmt) -> List[str]:
        out = []
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute):
                    base = f.value.id if isinstance(f.value, ast.Name) else (
                        f.value.attr if isinstance(f.value, ast.Attribute) else "?")
                    out.append(f"{base}.{f.attr}")
                elif isinstance(f, ast.Name):
                    out.append(f.id)
        return out


def _is_self_chain(node: ast.expr) -> bool:
    """True when ``node`` is an attribute chain rooted at ``self`` with at
    least one attribute level (``self``, ``self.sock``, ``self.sock.version``
    for the value part). Subscript roots use this on their ``value``."""
    depth = 0
    while isinstance(node, ast.Attribute):
        depth += 1
        node = node.value
    return isinstance(node, ast.Name) and node.id == "self" and depth >= 1


def _dotted_name(node: ast.expr) -> str:
    """Render an attribute chain as a dotted name with the leading ``self.``
    stripped, matching ``_render``'s normalization: ``self.sock.version`` ->
    ``sock.version`` (backlog 3.1 attribute carriers). Returns "" when the
    chain roots in anything but a plain name (a call or subscript result is
    not a liftable carrier)."""
    parts: List[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append(node.id)
    name = ".".join(reversed(parts))
    return name[len("self."):] if name.startswith("self.") else name


def _find_returns(body: List[ast.stmt]) -> List[ast.Return]:
    out = []
    for stmt in body:
        if isinstance(stmt, ast.Return):
            out.append(stmt)
        for field_stmt in ast.iter_child_nodes(stmt):
            if isinstance(field_stmt, ast.stmt) and not isinstance(field_stmt, (ast.FunctionDef, ast.ClassDef)):
                out.extend(_find_returns([field_stmt]))
    return out


def _swallows_all_paths(stmt: ast.If) -> bool:
    """Conservative check: does this if-statement return on every path through
    its body (so code after it can only run when its test is false)?"""
    return _terminates(list(stmt.body))


def _terminates(stmts: List[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, ast.Return):
            return True
        if isinstance(stmt, ast.If):
            if _terminates(list(stmt.body)) and stmt.orelse and _terminates(list(stmt.orelse)):
                return True
    return False


def _fold(node: ast.expr, consts: Dict[str, object]) -> ast.expr:
    """Replace constant Names and dotted constant chains with their literal
    values so ast.literal_eval can fold expressions like
    ``PHASE_HANDSHAKE`` or ``(ContentType.application_data,)``. Dotted keys
    cover imported module/class constants (``ContentType.application_data``)
    and single-assignment instance constants (``self.unfragmentedDataTypes``)."""
    if isinstance(node, ast.Name) and node.id in consts:
        return ast.Constant(value=consts[node.id])
    if isinstance(node, ast.Attribute):
        parts: List[str] = []
        cur: ast.expr = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            dotted = ".".join([cur.id] + list(reversed(parts)))
            if dotted in consts:
                return ast.Constant(value=consts[dotted])
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        return node
    changed = False
    for field_name, value in ast.iter_fields(node):
        if isinstance(value, ast.expr):
            new = _fold(value, consts)
            if new is not value:
                setattr(node, field_name, new)
                changed = True
        elif isinstance(value, list):
            new_list = []
            for item in value:
                if isinstance(item, ast.expr):
                    new_list.append(_fold(item, consts))
                    changed = True
                else:
                    new_list.append(item)
            if changed:
                setattr(node, field_name, new_list)
    return node


def flatten(lists) -> List[str]:
    out: List[str] = []
    for l in lists:
        out.extend(l)
    return out


def _substitute_name(text: str, name: str, value: str, deep: bool = False) -> str:
    import re

    # dotted keys must not match the prefix of a LONGER chain
    # (self.unfragmentedDataTypes must not eat self.unfragmentedDataTypes.x)
    tail = r"(?![\w.])" if deep else r"\b"
    return re.sub(rf"\b{re.escape(name)}{tail}", value, text)


class JoernAdapter:
    """Placeholder for a Joern (CPG) backed indexer for C/C++ targets.

    Doc 7.1 requires reusing Joern/LLVM/Clang or tree-sitter instead of
    building a frontend. Wiring Joern means: export the CPG14 for the pinned
    commit, run query steps for call graph / CFG / DDG around the protocol
    entry, and map results into :class:`FunctionInfo`/:class:`BranchSite`.
    Not implemented in this prototype; the interface is documented so the
    extension point is explicit.
    """

    def __init__(self, cpg_path: str) -> None:
        raise NotImplementedError(
            "Joern adapter is an extension point; this prototype ships the Python AST backend."
        )


class TreeSitterAdapter:
    """Placeholder for a tree-sitter backed indexer (see JoernAdapter)."""

    def __init__(self, language: str) -> None:
        raise NotImplementedError(
            "tree-sitter adapter is an extension point; this prototype ships the Python AST backend."
        )
