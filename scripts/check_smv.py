#!/usr/bin/env python3
"""NuSMV parse smoke test (backlog 3.5).

nuXmv itself is registration-gated, so this is NOT a model-checking run —
it is a strict parser for the bounded SMV subset `export_nuxmv` emits
(MODULE main / VAR / ASSIGN / one disjunctive TRANS per input event). Every
fresh run's `nuxmv/model.smv` must load under it before the verify script
accepts the run: an export the family cannot parse is a broken export, even
when the built-in BFS checker (which never reads the SMV) still passes.

What it catches that content tests do not: Python-literal leakage into
domains (``{None}`` from the ``unset`` type, ``True``/``False`` instead of
``TRUE``/``FALSE``), undeclared symbols in TRANS/ASSIGN (including an
``init(phase)`` when the model has no ``phase`` variable), empty or
inverted integer ranges, unbalanced parentheses, and stray characters.

Usage:
    python3 scripts/check_smv.py FILE [FILE ...]   # explicit exports
    python3 scripts/check_smv.py --root DIR        # every **/nuxmv/*.smv under DIR

Exits 0 with a one-line summary; exits 1 listing file:line errors.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from typing import Dict, List, Tuple

# tokens of the expression grammar we emit: identifiers, integers, and the
# operator/punctuation set (SMV: = != < <= > >= -> ! & | in, arithmetic + -
# inside next() updates, and .. , ( ) { })
_TOK_RE = re.compile(
    r"\s*(?:(\d+)|([A-Za-z_][A-Za-z0-9_]*)|(<=|>=|!=|->|[<>=!&|+-])"
    r"|([(){}.,])|(\S))")
_PY_LEAK = {"None", "True", "False"}  # Python literals, never valid SMV


def _tokenize(expr: str, where: str, errors: List[str]) -> List[Tuple[str, str]]:
    """(kind, text) tokens: 'int' | 'ident' | 'op' | 'punct'; appends errors
    for any character outside the emitted grammar."""
    toks: List[Tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        m = _TOK_RE.match(expr, pos)
        if m is None:
            break
        pos = m.end()
        if m.group(5):
            errors.append(f"{where}: stray character {m.group(5)!r}")
        elif m.group(1):
            toks.append(("int", m.group(1)))
        elif m.group(2):
            toks.append(("ident", m.group(2)))
        elif m.group(3):
            toks.append(("op", m.group(3)))
        elif m.group(4):
            toks.append(("punct", m.group(4)))
    return toks


def _strip_comments(text: str) -> str:
    return re.sub(r"\(\*.*?\*\)", " ", text, flags=re.S)


def _check_parens(toks: List[Tuple[str, str]], where: str,
                  errors: List[str]) -> None:
    depth_p = depth_b = 0
    for kind, txt in toks:
        if kind == "punct":
            if txt == "(":
                depth_p += 1
            elif txt == ")":
                depth_p -= 1
            elif txt == "{":
                depth_b += 1
            elif txt == "}":
                depth_b -= 1
            if depth_p < 0 or depth_b < 0:
                errors.append(f"{where}: unbalanced parentheses/braces")
                return
    if depth_p or depth_b:
        errors.append(f"{where}: unbalanced parentheses/braces")


def check_smv_text(text: str, name: str = "<text>") -> List[str]:
    """Validate one exported module; returns a list of `name:line: error`
    strings (empty = the export parses under the emitted grammar)."""
    errors: List[str] = []
    text = _strip_comments(text)
    lines = text.splitlines()
    # section structure: MODULE main, then VAR, then ASSIGN, then TRANS+
    saw_module = False
    section = None
    symbols: Dict[str, Tuple[str, List[str]]] = {}  # name -> (type, domain)
    events: List[str] = []
    seen_sections: List[str] = []
    for ln, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue
        where = f"{name}:{ln}"
        head = line.split()[0]
        if head == "MODULE":
            if saw_module:
                errors.append(f"{where}: duplicate MODULE declaration")
            if ln != 1 or line != "MODULE main":
                errors.append(f"{where}: expected exactly 'MODULE main' first")
            saw_module = True
            continue
        if head in ("VAR", "ASSIGN", "TRANS"):
            if head not in seen_sections:
                seen_sections.append(head)
            elif head != "TRANS":
                errors.append(f"{where}: duplicate {head} section")
            section = head
            continue
        if section is None:
            errors.append(f"{where}: statement before any section keyword")
            continue
        if section == "VAR":
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+);$", line)
            if m is None:
                errors.append(f"{where}: malformed VAR declaration")
                continue
            sym, typ = m.group(1), m.group(2).strip()
            toks = _tokenize(typ, where, errors)
            _check_parens(toks, where, errors)
            if sym in symbols:
                errors.append(f"{where}: duplicate symbol {sym}")
            if typ == "boolean":
                symbols[sym] = ("boolean", [])
            elif re.match(r"^(-?\d+)\.\.(-?\d+)$", typ):
                lo, hi = int(typ.split("..")[0]), int(typ.split("..")[1])
                if lo > hi:
                    errors.append(f"{where}: inverted range {typ}")
                symbols[sym] = ("range", [])
            elif typ.startswith("{") and typ.endswith("}"):
                vals = [v.strip() for v in typ[1:-1].split(",") if v.strip()]
                if not vals:
                    errors.append(f"{where}: empty enum domain")
                for v in vals:
                    if v in _PY_LEAK:
                        errors.append(
                            f"{where}: Python literal {v} leaked into the "
                            f"domain of {sym} (the unset-type limitation — "
                            f"no target may hit it)")
                    elif not re.match(r"^([A-Za-z_][A-Za-z0-9_]*|\d+)$", v):
                        errors.append(f"{where}: bad enum value {v!r}")
                symbols[sym] = ("enum", vals)
                if sym == "input_event":
                    events = vals
            else:
                errors.append(f"{where}: unknown type {typ!r}")
                symbols[sym] = ("?", [])
        elif section == "ASSIGN":
            m = re.match(r"^init\(([A-Za-z_][A-Za-z0-9_]*)\)\s*:=\s*(.+);$", line)
            if m is None:
                errors.append(f"{where}: malformed ASSIGN (only init(v) := c "
                              f"is emitted)")
                continue
            sym, val = m.group(1), m.group(2).strip()
            if sym not in symbols:
                errors.append(f"{where}: init of undeclared symbol {sym}")
            toks = _tokenize(val, where, errors)
            _check_parens(toks, where, errors)
            if len(toks) != 1:
                errors.append(f"{where}: init value must be one constant")
                continue
            kind, txt = toks[0]
            typ, dom = symbols.get(sym, ("?", []))
            if txt in _PY_LEAK:
                errors.append(f"{where}: Python literal {txt} as init value")
            elif kind == "ident" and txt not in ("TRUE", "FALSE"):
                if typ == "enum" and txt not in dom:
                    errors.append(f"{where}: {txt} not in {sym}'s domain")
                elif typ == "boolean":
                    errors.append(f"{where}: boolean {sym} initialized with "
                                  f"non-TRUE/FALSE {txt}")
            elif kind == "int" and typ == "enum":
                errors.append(f"{where}: int init for enum {sym}")
        elif section == "TRANS":
            m = re.match(r"^\(input_event\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\)"
                         r"\s*->\s*(.+)$", line)
            if m is None:
                errors.append(f"{where}: malformed TRANS (one "
                              f"(input_event = X) -> (...) per event)")
                continue
            if m.group(1) not in events:
                errors.append(f"{where}: event {m.group(1)} not in the "
                              f"input_event domain")
            toks = _tokenize(line, where, errors)
            _check_parens(toks, where, errors)
            # every identifier must be a declared symbol, an enum constant of
            # some declared domain, or TRUE/FALSE; `next(`/`init(` are only
            # legal wrapping a declared symbol
            constants = {v for _, (_, dom) in symbols.items() for v in dom}
            i = 0
            while i < len(toks):
                kind, txt = toks[i]
                if kind == "ident":
                    nxt = toks[i + 1] if i + 1 < len(toks) else None
                    if txt in ("next", "init"):
                        if nxt and nxt[0] == "punct" and nxt[1] == "(" \
                                and i + 2 < len(toks) and toks[i + 2][0] == "ident":
                            if toks[i + 2][1] not in symbols:
                                errors.append(
                                    f"{where}: {txt}() of undeclared symbol "
                                    f"{toks[i + 2][1]}")
                            i += 3
                            continue
                        errors.append(f"{where}: bare {txt} outside {txt}(sym)")
                    elif txt in _PY_LEAK:
                        errors.append(f"{where}: Python literal {txt} in TRANS")
                    elif txt not in symbols and txt not in constants \
                            and txt not in ("TRUE", "FALSE", "in"):
                        errors.append(f"{where}: undeclared symbol or unknown "
                                      f"constant {txt}")
                i += 1
    if not saw_module:
        errors.append(f"{name}: missing 'MODULE main' header")
    # section order: first occurrences must be VAR < ASSIGN < TRANS
    pos = {s: i for i, s in reversed(list(enumerate(seen_sections)))}
    if "VAR" in pos and "ASSIGN" in pos and pos["VAR"] > pos["ASSIGN"]:
        errors.append(f"{name}: VAR must precede ASSIGN")
    if "ASSIGN" in pos and "TRANS" in pos and pos["ASSIGN"] > pos["TRANS"]:
        errors.append(f"{name}: ASSIGN must precede TRANS")
    if events and "TRANS" not in seen_sections:
        errors.append(f"{name}: {len(events)} event(s) declared but no TRANS "
                      f"section (transitions lost in export?)")
    return errors


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help=".smv files to check")
    ap.add_argument("--root", help="check every **/nuxmv/*.smv under this dir")
    args = ap.parse_args(argv)
    files = list(args.files)
    if args.root:
        files += sorted(glob.glob(os.path.join(args.root, "**", "nuxmv", "*.smv"),
                                  recursive=True))
    if not files:
        print("no .smv files found (nothing to check)")
        return 0
    all_errors: List[str] = []
    for path in files:
        with open(path, "r", encoding="utf-8") as fh:
            all_errors += check_smv_text(fh.read(), name=path)
    if all_errors:
        print(f"FAIL: {len(all_errors)} problem(s)")
        for e in all_errors:
            print(" -", e)
        return 1
    print(f"OK: {len(files)} SMV export(s) parse under the emitted grammar "
          f"(nuXmv itself not run — registration-gated; parse smoke only)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
