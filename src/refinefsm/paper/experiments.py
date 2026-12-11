"""Expression and constant extraction for source-level V_state evidence.

Paper §5.1 asks the extractor to lift the dispatch/branch conditions over
session-context fields.  This module is a small, predictable C expression
parser used by :mod:`refinefsm.paper.statevars`:

- :func:`extract_constants` collects named integer constants from
  ``#define`` and C enum bodies (``HANDSHAKE_DONE``, ``ACCEPT_*``,
  ``SSH_SERVICE_REQUEST``, ...);
- :func:`parse_int_expression` evaluates a constant integer expression when
  every identifier is known;
- :func:`parse_decision` turns a branch condition into a decision model:
  either an explicit value set (``state == A || state == B``) or an
  explicit predicate (``x > 5``), or ``None`` when the expression is not
  decidable with the known constants.

It is deliberately *not* a compiler: unknown identifiers yield ``None``
rather than a guessed value, so a field is never classified from a
hallucinated domain.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

__all__ = [
    "Decision",
    "ParseError",
    "extract_constants",
    "parse_int_expression",
    "parse_decision",
]


class ParseError(ValueError):
    """The expression is valid C but outside the supported subset."""


@dataclass(frozen=True)
class Decision:
    """A normalised field decision.

    ``values`` is the explicit admitted value set (``state == X || ...``);
    ``predicate`` is an opaque arithmetic comparison (``x > 5``) that the
    caller can evaluate for a concrete probe value.  ``var`` is the field
    name, without ``->``/``.``.
    """

    var: str
    values: tuple[int, ...] = ()
    predicate: Optional[str] = None

    def admits(self, value: int) -> Optional[bool]:
        if self.values:
            return int(value) in self.values
        pred = (self.predicate or "").strip()
        masked = re.match(
            r"^\(?([A-Za-z_]\w*)\)?\s*&\s*(\d+)\s*==\s*(\d+)$", pred)
        if masked:
            return (int(value) & int(masked.group(2))) == int(masked.group(3))
        m = re.match(r"^(\S+)\s*(==|!=|<=|>=|<|>)\s*(\S+)$", pred)
        if not m:
            return None
        lhs, op, rhs = m.group(1), m.group(2), m.group(3)

        def as_int(text: str) -> Optional[int]:
            try:
                return int(text, 0)
            except ValueError:
                return None

        a, b = as_int(lhs), as_int(rhs)
        if a is not None and b is not None:
            left, right = a, b
        elif a is None and b is not None:
            left, right = int(value), b
        elif a is not None and b is None:
            left, right = a, int(value)
        else:
            return None
        return {"==": left == right, "!=": left != right,
                "<": left < right, ">": left > right,
                "<=": left <= right, ">=": left >= right}[op]

    def to_dict(self) -> dict:
        return {"var": self.var, "values": list(self.values),
                "predicate": self.predicate}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Decision":
        return cls(var=str(raw.get("var", "")),
                   values=tuple(int(v) for v in (raw.get("values") or ())),
                   predicate=raw.get("predicate"))


_DEFINE = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+([^\n]+?)\s*$", re.M)
_ENUM_BODY = re.compile(r"\benum\b[^;{]*\{(.*?)\}", re.S)
_ENUM_ITEM = re.compile(r"([A-Za-z_]\w*)\s*(?:=\s*([^,}]+))?")


def extract_constants(text: str) -> dict[str, int]:
    """Named integer constants from #defines and enum bodies."""
    consts: dict[str, int] = {}

    def add(name: str, expr: str) -> None:
        expr = re.sub(r"/\*.*?\*/", " ", expr, flags=re.S)
        expr = re.sub(r"//.*", " ", expr)
        value = parse_int_expression(expr.strip(), consts)
        if value is not None:
            consts[name] = value

    for m in _DEFINE.finditer(text):
        add(m.group(1), m.group(2))
    for body in _ENUM_BODY.findall(text):
        nxt = 0
        for item in body.split(","):
            im = _ENUM_ITEM.match(item.strip())
            if not im:
                continue
            name, expr = im.group(1), im.group(2)
            if expr is None:
                value = nxt
            else:
                value = parse_int_expression(expr.strip(), consts)
                if value is None:
                    continue
            consts[name] = value
            nxt = value + 1
    # A second pass resolves chains (#define A B, A = B + 1).
    changed = True
    while changed:
        changed = False
        for m in _DEFINE.finditer(text):
            if m.group(1) in consts:
                continue
            add(m.group(1), m.group(2))
            changed = changed or m.group(1) in consts
    return consts


def _eval_ast(node, consts: Mapping[str, int]) -> Optional[int]:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, consts)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast(node.operand, consts)
        if v is None:
            return None
        if isinstance(node.op, (ast.USub, ast.Invert)):
            return -v if isinstance(node.op, ast.USub) else ~v
        return v
    if isinstance(node, ast.BinOp):
        a, b = _eval_ast(node.left, consts), _eval_ast(node.right, consts)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, (ast.Div, ast.FloorDiv)) and b:
            return a // b
        if isinstance(node.op, ast.Mod) and b:
            return a % b
        if isinstance(node.op, ast.LShift):
            return a << b
        if isinstance(node.op, ast.RShift):
            return a >> b
        if isinstance(node.op, ast.BitOr):
            return a | b
        if isinstance(node.op, ast.BitAnd):
            return a & b
        if isinstance(node.op, ast.BitXor):
            return a ^ b
    return None


def parse_int_expression(expr: str,
                         consts: Mapping[str, int]) -> Optional[int]:
    """Evaluate a constant integer expression, or ``None``."""
    expr = expr.strip()
    if not expr:
        return None
    expr = re.sub(r"\b(0[xX][0-9A-Fa-f]+|\d+)[uUlL]+\b", r"\1", expr)
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    return _eval_ast(tree, consts)


_VAR = re.compile(
    r"(?:[A-Za-z_]\w*(?:\s*->\s*[A-Za-z_]\w*|\s*\.\s*[A-Za-z_]\w*)*)"
    r"\s*(?:==|!=|<=|>=|<|>)")
_MASKED = re.compile(
    r"\(\s*([A-Za-z_]\w*(?:\s*->\s*\w+|\s*\.\s*\w+)*)"
    r"\s*&\s*([^)]+)\)")
_COMPARE = re.compile(
    r"([A-Za-z_]\w*(?:\s*->\s*\w+|\s*\.\s*\w+)*)"
    r"\s*(==|!=|<=|>=|<|>)\s*([^&|()]+)")


def _leaf_name(expr: str) -> str:
    m = re.search(r"([A-Za-z_]\w*)\s*$", expr.strip())
    return m.group(1) if m else expr.strip()


def parse_decision(expr: str,
                   consts: Mapping[str, int]) -> Optional[Decision]:
    """Parse ``var == C [|| var == D]`` or ``var <op> C`` into a Decision.

    Returns ``None`` when the condition is not a single-field decision over
    known integer constants.
    """
    expr = " ".join(expr.split())
    if not expr:
        return None
    # Masked dispatch: `(state & MASK) == VALUE`.
    m = _MASKED.search(expr)
    if m:
        mask = parse_int_expression(m.group(2), consts)
        if mask is None:
            return None
        cm = re.search(r"\)\s*==\s*(0[xX][0-9A-Fa-f]+|\d+)", expr)
        if cm is None:
            return None
        val = parse_int_expression(cm.group(1), consts)
        if val is None:
            return None
        return Decision(_leaf_name(m.group(1)),
                        predicate=f"({m.group(1)})&{mask} == {val}")
    # OR-chains of equality on one field.
    if "||" in expr:
        values: list[int] = []
        var = None
        for part in expr.split("||"):
            d = parse_decision(part, consts)
            if d is None or d.predicate is not None:
                return None
            if var is None:
                var = d.var
            elif var != d.var:
                return None
            values.extend(d.values)
        return Decision(var, values=tuple(sorted(set(values))))
    # Single comparison.
    m = _COMPARE.search(expr)
    if m is None:
        return None
    var = _leaf_name(m.group(1))
    op = m.group(2)
    rhs_text = re.split(r"\s*(?:&&|\|\||\?|:)\s*", m.group(3))[0]
    rhs = parse_int_expression(rhs_text.strip(), consts)
    if rhs is None:
        return None
    if op == "==":
        return Decision(var, values=(rhs,))
    if op == "!=":
        return Decision(var, predicate=f"{var} != {rhs}")
    return Decision(var, predicate=f"{var} {op} {rhs}")
