"""Paper learning mode (§5.3, Eq. 1): E0 = {epsilon} U Sigma,
full-trajectory cells, epsilon cell = sigma(prefix), no merge/minimize.
"""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from refinefsm.learner import AlphabetAbstraction, MealyLearner  # noqa: E402


class BaseSul:
    def __init__(self):
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        return self._run(list(seq))

    def symbol_fingerprint(self, symbol, prefix=None):
        return (("fp",), ("fp",))


class ToggleSul(BaseSul):
    """open/close flip sigma; ping answers by state; x is state-blind."""

    def _run(self, seq):
        opened = False
        out = []
        for s in seq:
            if s == "open":
                opened = True
                o = "opened"
            elif s == "close":
                opened = False
                o = "closed"
            elif s == "ping":
                o = "hi" if opened else "lo"
            elif s == "x":
                o = "same"
            else:
                o = "?"
            out.append({"out": o, "err": None,
                        "var": "1" if opened else "0"})
        return out

    def initial_sigma(self):
        return "0"


class HiddenSuffixSul(BaseSul):
    """The full-trajectory cell case.

    ``z`` sets a hidden flag; ``w`` answers by the flag only AFTER z;
    ``f`` always answers "same".  For prefix a vs b the suffix (z,w,f)
    has the same first (z) and last (f) outputs but a different middle
    output (w), so a last-output-only cell would merge them.
    """

    def _run(self, seq):
        flag = False
        h = None
        out = []
        for s in seq:
            if s == "a":
                h = 1
                o = "go"
            elif s == "b":
                h = 2
                o = "go"
            elif s == "z":
                flag = True
                o = "same"
            elif s == "w":
                if flag:
                    o = "w1" if h == 1 else "w2"
                else:
                    o = "w0"
                flag = False
            elif s == "f":
                o = "same"
            else:
                o = "?"
            out.append({"out": o, "err": None, "var": "1"})
        return out

    def initial_sigma(self):
        return "1"


class DistinctFuturesSul(BaseSul):
    """States 0/1 share all single-step outputs; only a longer suffix splits.

    var is constant, so the epsilon column cannot split them; closure +
    consistency must grow E with a two-step suffix.
    """

    TRANS = {
        0: {"a": (1, "o1"), "b": (0, "o2")},
        1: {"a": (2, "o1"), "b": (1, "o2")},
        2: {"a": (0, "o3"), "b": (2, "o2")},
    }

    def _run(self, seq):
        state = 0
        out = []
        for s in seq:
            nxt, o = self.TRANS[state][s]
            state = nxt
            out.append({"out": o, "err": None, "var": "0"})
        return out

    def initial_sigma(self):
        return "0"


class DupSul(BaseSul):
    """dup1/dup2 are behaviorally identical; paper mode must not merge
    them into one alphabet class."""

    def _run(self, seq):
        out = []
        for s in seq:
            o = {"dup1": "d", "dup2": "d", "end": "e"}[s]
            out.append({"out": o, "err": None, "var": "0"})
        return out

    def initial_sigma(self):
        return "0"


class BudgetSul(BaseSul):
    def _run(self, seq):
        return [{"out": "o", "err": None, "var": "0"} for _ in seq]

    def initial_sigma(self):
        return "0"


def learn(sul, names, **kw):
    kw.setdefault("state_identity", "paper")
    learner = MealyLearner(sul, AlphabetAbstraction(names), **kw)
    return learner, learner.hypothesis()


class TestPaperEqCells(unittest.TestCase):
    def test_states_distinct_by_sigma(self):
        learner, h = learn(ToggleSul(), ["open", "close", "ping", "x"])
        self.assertTrue(h.get("complete"), h)
        self.assertEqual(h["state_identity"], "paper")
        self.assertEqual(len(h["states"]), 2)
        # E0 contains epsilon + every single-step symbol.
        self.assertGreaterEqual(h["e_zero"], 1 + 4)
        # open/close have distinct sigma, ping answers by state.
        outs = {(e["class"], e["from"]): e["output"]
                for e in h["edges"]}
        self.assertTrue(any("hi" in v for v in outs.values()))
        self.assertTrue(any("lo" in v for v in outs.values()))

    def test_full_trajectory_cell_catches_middle_divergence(self):
        sul = HiddenSuffixSul()
        learner = MealyLearner(
            sul, AlphabetAbstraction(["a", "b", "z", "w", "f"]),
            state_identity="paper")
        suffix = ("z", "w", "f")
        left = learner._paper_cell(("a",), suffix)
        right = learner._paper_cell(("b",), suffix)
        self.assertNotEqual(left, right)
        # The last output alone is identical ("same") for both.
        import ast
        self.assertEqual(dict(ast.literal_eval(left)[-1])["out"], "same")
        self.assertEqual(dict(ast.literal_eval(right)[-1])["out"], "same")

    def test_epsilon_cell_is_sigma(self):
        learner = MealyLearner(
            ToggleSul(), AlphabetAbstraction(["open", "close", "ping", "x"]),
            state_identity="paper")
        self.assertEqual(learner._paper_cell((), ()), "S:0")
        self.assertEqual(learner._paper_cell(("open",), ()), "S:1")

    def test_closure_grows_e_with_longer_suffix(self):
        learner = MealyLearner(
            DistinctFuturesSul(), AlphabetAbstraction(["a", "b"]),
            state_identity="paper")
        # Simulate a counterexample-pinned two-step suffix (an EQ would
        # discover it; the table's job is to split on it).
        learner.E = [(), ("a", "a"), ("a",), ("b",)]
        h = learner.hypothesis()
        self.assertTrue(h.get("complete"), h)
        self.assertEqual(len(h["states"]), 3)
        self.assertGreater(h["e_zero"], 1 + 2)

    def test_no_fingerprint_merge(self):
        _learner, h = learn(DupSul(), ["dup1", "dup2", "end"])
        self.assertTrue(h.get("complete"), h)
        classes = h["alphabet"]
        by_member = {m: c for c, members in classes.items()
                     for m in members}
        self.assertIn("dup1", by_member)
        self.assertIn("dup2", by_member)
        self.assertNotEqual(by_member["dup1"], by_member["dup2"])

    def test_budget_returns_structured_incomplete(self):
        _learner, h = learn(BudgetSul(), ["a", "b"], max_runs=1)
        self.assertFalse(h.get("complete"))
        self.assertEqual(h["status"], "incomplete")
        self.assertEqual(h["incomplete"]["reason"], "run_budget_exhausted")

    def test_legacy_modes_untouched(self):
        # A row-mode learner still works on the same SUL.
        learner = MealyLearner(
            ToggleSul(), AlphabetAbstraction(["open", "close", "ping", "x"]))
        h = learner.hypothesis()
        self.assertTrue(h.get("complete"), h)
        self.assertNotEqual(h.get("state_identity"), "paper")


if __name__ == "__main__":
    unittest.main()
