"""§5.3 paper L* wrapper and the conformance (equivalence) scan.

The learner itself lives in ``refinefsm.learner`` (``state_identity="paper"``).
This module adds the missing equivalence-query loop the paper assumes when
it says "closure and consistency follow the standard Mealy L* process":

- enumerate concrete words up to a depth (default 2) over the extended
  alphabet;
- run each word once on the SUL and simulate the learned machine;
- on the first mismatch, feed the concrete word to
  ``MealyLearner.apply_counterexample`` (paper mode pins the suffix);
- relearn until clean or the budget/round limit is hit.

The scan is deliberately disclosed as an implementation choice beyond the
literal §5.3 text: L* needs membership AND equivalence queries; the paper
describes only the table.
"""

from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..learner import AlphabetAbstraction, MealyLearner

__all__ = ["ConformanceResult", "PaperConformanceScan", "PaperLStar",
           "bounded_machine"]


def bounded_machine(sul, symbols: Sequence[str], *, depth: int = 1,
                    max_sequences: int = 20000) -> dict:
    """A deliberately bounded Mealy skeleton over a short word depth.

    The full paper-mode ``L*`` observation table can fail to close on SSH
    process/teacher SULs within a campaign budget.  This fallback runs all
    words up to ``depth`` and keys a state by the last observation's
    ``(var, out, err)`` signature; edges are the one-symbol extensions.
    It is reported with ``status="bounded"`` and never presented as a full
    ``L*`` machine.
    """
    symbols = [str(s) for s in symbols]

    def obs_of(word):
        out = sul.run_sequence(list(word))
        return out[-1] if out else {}

    def sig(step):
        if not isinstance(step, dict):
            return (str(step), "", "")
        return (str(step.get("var", "")), str(step.get("out", "")),
                repr(step.get("err")))

    cache: dict[tuple, dict] = {}
    states: dict[tuple, str] = {}
    access: dict[str, list] = {}
    edges = []
    seqs = [()]
    frontier = [()]
    for _ in range(depth):
        nxt = []
        for word in frontier:
            for sym in symbols:
                w = word + (sym,)
                if len(seqs) >= max_sequences:
                    break
                seqs.append(w)
                nxt.append(w)
        frontier = nxt
    for word in seqs:
        if word not in cache:
            cache[word] = obs_of(word)
        key = sig(cache[word])
        if key not in states:
            states[key] = f"b{len(states)}"
            access[states[key]] = list(word)
    for word in seqs:
        q = states[sig(cache[word])]
        for sym in symbols:
            w = word + (sym,)
            if w not in cache:
                if len(cache) >= max_sequences * max(1, len(symbols)):
                    continue
                cache[w] = obs_of(w)
            k = sig(cache[w])
            if k not in states:
                states[k] = f"b{len(states)}"
                access[states[k]] = list(w)
            edges.append({"from": q, "class": sym,
                          "to": states[k], "output": str(
                              cache[w].get("out", "")
                              if isinstance(cache[w], dict) else cache[w])})
    return {
        "status": "bounded",
        "complete": False,
        "bounded_depth": int(depth),
        "states": sorted(states.values()),
        "edges": edges,
        "alphabet": {s: [s] for s in symbols},
        "state_count_raw": len(states),
        "membership_queries": len(cache),
        "runs": getattr(sul, "runs", len(cache)),
        "note": "bounded signature skeleton (var,out,err); not full L*",
    }


@dataclass
class ConformanceResult:
    clean: bool
    counterexamples: list = field(default_factory=list)
    words_checked: int = 0
    runs: int = 0
    truncated: bool = False
    note: str = ""

    def to_dict(self) -> dict:
        return {"clean": self.clean,
                "counterexamples": list(self.counterexamples),
                "words_checked": self.words_checked,
                "runs": self.runs, "truncated": self.truncated,
                "note": self.note}


def _cell_to_dict(cell) -> dict:
    """Parse a paper cell (one-step trajectory) into a dict.

    A non-empty-suffix cell is ``repr([[ (key, value), ... ]])`` (one
    inner step per suffix symbol).  The conformance scan compares the
    current step, i.e. the last inner step for a one-symbol suffix.
    """
    try:
        raw = ast.literal_eval(cell) if isinstance(cell, str) else cell
    except (ValueError, SyntaxError):
        return {}
    try:
        if isinstance(raw, list) and raw and isinstance(raw[0],
                                                        (list, tuple)):
            step = raw[-1]
            return {k: v for k, v in step}
        return {k: v for k, v in raw}
    except (TypeError, ValueError):
        return {}


class PaperConformanceScan:
    def __init__(self, learner: MealyLearner, sul,
                 symbols: Optional[Sequence[str]] = None,
                 *, depth: int = 2, max_words: int = 20000) -> None:
        self.learner = learner
        self.sul = sul
        if symbols is None:
            symbols = [m for c in learner.abs.classes
                       for m in learner.abs.members(c)]
        self.symbols = list(symbols)
        self.depth = int(depth)
        self.max_words = int(max_words)

    def _model(self, hypothesis) -> dict:
        edges = {}
        for e in hypothesis.get("edges", ()):
            edges[(e["from"], e["class"])] = (e["to"], e["output"])
        return edges

    def run(self, hypothesis) -> ConformanceResult:
        edges = self._model(hypothesis)
        if not edges:
            return ConformanceResult(
                clean=False, note="empty_hypothesis")
        root = "q0"
        words_checked = 0
        trunc = False
        for depth in range(1, self.depth + 1):
            for word in itertools.product(self.symbols, repeat=depth):
                if words_checked >= self.max_words:
                    trunc = True
                    break
                words_checked += 1
                obs = self.sul.run_sequence(list(word))
                state = root
                mismatch = None
                for i, (sym, step) in enumerate(zip(word, obs)):
                    cls = self.learner.abs.class_of(sym)
                    nxt = edges.get((state, cls))
                    if nxt is None:
                        mismatch = {"word": list(word[:i + 1]),
                                    "reason": "missing_edge",
                                    "state": state, "symbol": sym}
                        break
                    target, cell = nxt
                    predicted = _cell_to_dict(cell)
                    actual = dict(step) if isinstance(step, dict) \
                        else {"out": str(step)}
                    if predicted and predicted != actual:
                        mismatch = {"word": list(word[:i + 1]),
                                    "reason": "observation_mismatch",
                                    "state": state, "symbol": sym,
                                    "predicted": predicted,
                                    "actual": actual}
                        break
                    state = target
                if mismatch is not None:
                    return ConformanceResult(
                        clean=False, counterexamples=[mismatch],
                        words_checked=words_checked,
                        runs=getattr(self.sul, "runs", 0),
                        truncated=trunc)
            if trunc:
                break
        return ConformanceResult(
            clean=True, words_checked=words_checked,
            runs=getattr(self.sul, "runs", 0), truncated=trunc,
            note=("word budget truncated" if trunc else ""))


class PaperLStar:
    """Hypothesis → conformance scan → counterexample → relearn loop."""

    def __init__(self, sul, symbols: Sequence[str], *,
                 max_runs: Optional[int] = None,
                 max_rounds: Optional[int] = None,
                 conformance_depth: int = 2,
                 conformance_max_words: int = 20000,
                 max_ce_rounds: int = 8) -> None:
        self.sul = sul
        self.symbols = list(symbols)
        self.max_ce_rounds = int(max_ce_rounds)
        self.conformance_depth = int(conformance_depth)
        self.conformance_max_words = int(conformance_max_words)
        self.learner = MealyLearner(
            sul, AlphabetAbstraction(self.symbols),
            state_identity="paper", max_runs=max_runs,
            max_rounds=max_rounds)
        self.history: list[dict] = []

    def learn(self) -> dict:
        last = {}
        for rnd in range(self.max_ce_rounds):
            h = self.learner.hypothesis()
            last = h
            if not h.get("complete"):
                return {"hypothesis": h, "conformance": None,
                        "ce_rounds": rnd,
                        "status": h.get("status", "incomplete"),
                        "history": self.history}
            scan = PaperConformanceScan(
                self.learner, self.sul, self.symbols,
                depth=self.conformance_depth,
                max_words=self.conformance_max_words).run(h)
            self.history.append(scan.to_dict())
            if scan.clean:
                return {"hypothesis": h, "conformance": scan.to_dict(),
                        "ce_rounds": rnd, "status": "complete",
                        "history": self.history}
            for ce in scan.counterexamples:
                self.learner.apply_counterexample(ce["word"])
        return {"hypothesis": last, "conformance": self.history[-1]
                if self.history else None,
                "ce_rounds": self.max_ce_rounds,
                "status": "incomplete", "history": self.history,
                "note": "counterexample round limit reached"}
