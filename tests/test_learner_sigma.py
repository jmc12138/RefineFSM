"""Sigma identity (paper revision 2026-10-31): the 10:01 edition
defines the GRAY-BOX CONJUNCTION - s1 =~ s2 iff sigma(s1) == sigma(s2)
AND their external rows agree on E, where E is the ablation-recorded
pi_q suffix set (seed_suffixes) and never grows by random search.
A fresh sigma still splits directly (no suffix search); the row
conjunct is the residual safety net: same sigma, different futures =
a missed state variable, and the conjunction splits instead of
silently merging. With an empty seed the conjunction collapses to
pure sigma at one run per edge."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.learner import MealyLearner, AlphabetAbstraction  # noqa: E402


class VarSul:
    """Mock whose 'var' channel IS the state: open/close flip it;
    'ping' answers differently BY STATE (output tracks the var) and
    'x' answers the SAME everywhere (output carries no state info).
    A pure-noise symbol 'noise' toggles a parity bit the var channel
    reports as its SECOND character - a non-state variable for the
    projection test. (An UNBOUNDED counter here hangs sigma explore
    forever - the paper's line-223 state explosion, demonstrated
    live on the first version of this test.)"""

    def __init__(self):
        self.runs = 0
        self._open = False
        self._parity = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        self._open = False
        self._parity = 0
        obs = []
        for s in seq:
            if s == "open":
                self._open = True
            elif s == "close":
                self._open = False
            elif s == "noise":
                self._parity ^= 1
            var = ("1" if self._open else "0") + str(self._parity)
            out = {"open": "opened", "close": "closed",
                   "ping": "hi" if self._open else "lo",
                   "noise": "n", "x": "same"}[s]
            obs.append({"out": out, "var": var})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return (("fp-" + symbol,), ())


NAMES = ["open", "close", "ping", "x", "noise"]


def learn(**kw):
    sul = VarSul()
    learner = MealyLearner(sul, AlphabetAbstraction(NAMES), **kw)
    return sul, learner, learner.hypothesis()


class ResidualSul:
    """The paper's residual-signature case, live: 'var' is CONSTANT
    post-step (sigma cannot split), but a HIDDEN flag the declared
    view misses changes the future - 'p' answers by it. The 08:31
    pure-sigma form merges a and b into one state (wrong machine);
    the 10:01 conjunction splits them on the seeded pi_q rows."""

    def __init__(self):
        self.runs = 0
        self._hidden = None

    def run_sequence(self, seq):
        self.runs += len(seq)
        self._hidden = None
        obs = []
        for s in seq:
            if s == "a":
                self._hidden = "A"
            elif s == "b":
                self._hidden = "B"
            out = {"a": "go", "b": "go", "p": self._hidden or "?"}[s]
            obs.append({"out": out, "var": "1"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return (("fp-" + symbol,), ())


class TestSigmaIdentity(unittest.TestCase):

    def test_states_are_distinct_var_values(self):
        _, _, h = learn(state_identity="sigma")
        # var domain = {00, 01, 10, 11} plus the epsilon access's ""
        # (the fresh-connection state - no pre-first-step snapshot is
        # observable under the SUL contract, and no post-step var is
        # ever empty, so it stays distinct) -> 5 states
        self.assertEqual(len(h["states"]), 5)
        self.assertEqual(h["state_identity"], "sigma")

    def test_no_suffix_experiments(self):
        # empty seed (the default): the conjunction collapses to pure
        # sigma - one run per explored (access) edge: states 5 x
        # classes 5, plus the epsilon probe, NO E-column queries
        sul, learner, h = learn(state_identity="sigma")
        self.assertEqual(h["membership_queries"], 5 * 5 + 1)
        self.assertEqual(len(learner.T), 0)

    def test_conjunction_splits_residual(self):
        # sigma alone sees ONE post-step state ("1" after a, b AND
        # p); the seeded pi_q rows expose the hidden flag -> 4
        # states: root "" plus A / B / None (p from root leaves
        # hidden unset - a genuinely distinct future, "?" on p)
        l0 = MealyLearner(ResidualSul(),
                          AlphabetAbstraction(["a", "b", "p"]),
                          state_identity="sigma")
        h0 = l0.hypothesis()
        self.assertEqual(len(h0["states"]), 2)   # pure-sigma: merged
        l1 = MealyLearner(ResidualSul(),
                          AlphabetAbstraction(["a", "b", "p"]),
                          state_identity="sigma",
                          seed_suffixes=[("p",)])
        h1 = l1.hypothesis()
        self.assertEqual(len(h1["states"]), 4)   # conjunction: split
        self.assertEqual(h1["seed_suffixes"], 1)
        # sigma audit P3 gap 3: the seeded run really pays for the
        # E column - more queries than the empty seed, and the row
        # cache (sigma mode's home for cells - T is the row-mode
        # table and stays empty) holds the computed cells
        self.assertGreater(h1["membership_queries"],
                           h0["membership_queries"])
        self.assertTrue(l1._row_cache)
        p_outs = sorted(e["output"] for e in h1["edges"]
                        if e["class"] == "p")
        self.assertEqual(len(p_outs), 4)         # distinct per state

    def test_conjunction_merges_when_rows_agree(self):
        # same residual SUL but the hidden flag never manifests on
        # the seeded suffix: rows agree, the merge stands (E is the
        # RECORDED set - it does not hunt for better suffixes)
        class DormantResidual(ResidualSul):
            def run_sequence(self, seq):
                self.runs += len(seq)
                self._hidden = None
                for _ in seq:
                    pass
                return [{"out": "flat", "var": "1"} for _ in seq]

        h = MealyLearner(DormantResidual(),
                         AlphabetAbstraction(["a", "b", "p"]),
                         state_identity="sigma",
                         seed_suffixes=[("p",)]).hypothesis()
        self.assertEqual(len(h["states"]), 2)    # rows identical

    def test_sigma_differs_rows_agree_still_splits(self):
        # sigma audit P3 gap 1: rows agreeing can NEVER license a
        # merge across DIFFERENT sigma values - the first conjunct
        # does that work alone (E non-empty, every row identical)
        class SigmaTagSul:
            def __init__(self):
                self.runs = 0
                self._tag = None

            def run_sequence(self, seq):
                self.runs += len(seq)
                self._tag = None
                obs = []
                for s in seq:
                    if s == "a":
                        self._tag = "A"
                    elif s == "b":
                        self._tag = "B"
                    obs.append({"out": "flat", "var": self._tag or "z"})
                return obs

            def symbol_fingerprint(self, symbol, prefix=()):
                return (("fp-" + symbol,), ())

        learner = MealyLearner(SigmaTagSul(),
                               AlphabetAbstraction(["a", "b", "p"]),
                               state_identity="sigma",
                               seed_suffixes=[("p",)])
        h = learner.hypothesis()
        # 4 states: "" / z / A / B - p-from-root leaves the tag unset
        # so z is a genuine fourth sigma, and A/B stay split from z
        # despite every row agreeing
        self.assertEqual(len(h["states"]), 4)
        self.assertTrue(learner._row_cache)      # the seed really ran

    def test_second_round_reruns_after_sul_change(self):
        # sigma audit P3 gap 2 + the entry cache reset: a SECOND
        # hypothesis() after the SUL changed underneath must re-query
        # (the audit's probe C showed stale _sigma_cache emitting the
        # pre-mutation machine at zero additional queries)
        class FlipSul(VarSul):
            def __init__(self):
                super().__init__()
                self.flat = False

            def run_sequence(self, seq):
                obs = super().run_sequence(seq)
                if self.flat:
                    obs = [{"out": "same", "var": "9"} for _ in obs]
                return obs

        sul = FlipSul()
        learner = MealyLearner(sul, AlphabetAbstraction(NAMES),
                               state_identity="sigma")
        h1 = learner.hypothesis()
        sul.flat = True                     # the SUL changes mid-life
        h2 = learner.hypothesis()
        self.assertGreater(h2["membership_queries"],
                           h1["membership_queries"])
        self.assertNotEqual(h2["states"], h1["states"])

    def test_output_only_difference_never_splits(self):
        _, _, h = learn(state_identity="sigma")
        # 'x' answers 'same' everywhere: its edge label carries no
        # state info, and sigma never splits on labels (row mode
        # would agree here only because var happens to agree too)
        outs = {e["class"]: e["output"] for e in h["edges"]
                if e["from"] == h["states"][0]}
        self.assertEqual(
            outs["x"],
            repr(sorted({"out": "same", "var": "00"}.items())))

    def test_projection_filters_noise(self):
        # project onto the admitted offsets only (first char): the
        # parity bit in char 2 is a non-state variable and CANNOT split
        _, learner, h = learn(state_identity="sigma")
        # without projection: 5 states (epsilon + parity 0/1 x open
        # 0/1); with projection: epsilon + {"0","1"} = 3 states
        self.assertEqual(len(h["states"]), 5)
        sul2 = VarSul()
        lp = MealyLearner(sul2, AlphabetAbstraction(NAMES),
                          state_identity="sigma")
        orig = lp._sigma_of

        def projected(s):
            sig, label = orig(s)
            return (sig[:1] if sig else sig, label)
        lp._sigma_of = projected
        h2 = lp.hypothesis()
        self.assertEqual(len(h2["states"]), 3)

    def test_empty_poststep_sigma_raises(self):
        # audit finding 11: a post-step snapshot of "" would alias the
        # initial state q0 (whose legitimate sigma IS "") - the guard
        # turns silent aliasing into a loud failure
        class SilentSul:
            def run_sequence(self, seq):
                return [{"out": "ok", "var": ""} for _ in seq]

            def symbol_fingerprint(self, symbol, prefix=()):
                return (("fp-" + symbol,), ())

        learner = MealyLearner(SilentSul(),
                               AlphabetAbstraction(["a"]),
                               state_identity="sigma")
        with self.assertRaises(ValueError):
            learner.hypothesis()

    def test_row_mode_regression_intact(self):
        _, _, h = learn()
        self.assertNotIn("state_identity", h)
        self.assertGreater(h["membership_queries"],
                           4 * 5)   # suffix experiments still running


if __name__ == "__main__":
    unittest.main()
