"""Snapshot-proposes / behavior-confirms state identity contracts."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.learner import MealyLearner, AlphabetAbstraction  # noqa: E402


class GuidedSul:
    """Two snapshot values with no behavioral meaning on suffix p."""
    def __init__(self):
        self.runs = 0
        self.tag = None

    def run_sequence(self, seq):
        self.runs += len(seq)
        self.tag = None
        obs = []
        for symbol in seq:
            if symbol in ("a", "b"):
                self.tag = symbol.upper()
            obs.append({"out": "flat", "var": self.tag or "z"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return (("fp-" + symbol,), ())


class HiddenSul:
    """Constant snapshot; p exposes and optionally clears a hidden flag."""
    def __init__(self, clear_on_p=False):
        self.runs = 0
        self.hidden = None
        self.clear_on_p = clear_on_p

    def run_sequence(self, seq):
        self.runs += len(seq)
        self.hidden = None
        obs = []
        for symbol in seq:
            if symbol in ("a", "b"):
                self.hidden = symbol.upper()
            out = "go"
            if symbol == "p":
                out = self.hidden or "?"
                if self.clear_on_p:
                    self.hidden = None
            obs.append({"out": out, "var": "1"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return (("fp-" + symbol,), ())


class DeepHiddenSul:
    """The hidden difference needs the two-symbol discriminator c,p."""
    def __init__(self):
        self.runs = 0
        self.hidden = False
        self.armed = False

    def run_sequence(self, seq):
        self.runs += len(seq)
        self.hidden = self.armed = False
        obs = []
        for symbol in seq:
            if symbol == "a":
                self.hidden = True
            elif symbol == "c" and self.hidden:
                self.armed = True
            out = "flat"
            if symbol == "p" and self.armed:
                out = "hidden"
            obs.append({"out": out, "var": "1"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return (("fp-" + symbol,), ())


class TestSnapshotGuidedIdentity(unittest.TestCase):
    def test_different_snapshots_with_equal_behavior_merge(self):
        learner = MealyLearner(
            GuidedSul(), AlphabetAbstraction(["a", "b", "p"]),
            state_identity="snapshot_guided", seed_suffixes=[("p",)])
        h = learner.hypothesis()
        self.assertEqual(len(h["states"]), 1)
        self.assertEqual(h["state_identity"], "snapshot_guided")
        self.assertTrue(h["snapshot_merges"])
        self.assertFalse(h["snapshot_collisions"])

    def test_same_snapshot_behavior_split_emits_collision_triple(self):
        learner = MealyLearner(
            HiddenSul(), AlphabetAbstraction(["a", "b", "p"]),
            state_identity="snapshot_guided", seed_suffixes=[("p",)])
        h = learner.hypothesis()
        self.assertEqual(len(h["states"]), 3)  # root, hidden=A, hidden=B
        self.assertTrue(h["snapshot_collisions"])
        collision = h["snapshot_collisions"][0]
        self.assertEqual(collision["pi"], ["p"])
        self.assertIn("s1", collision)
        self.assertIn("s2", collision)

    def test_disc_uses_complete_suffix_trajectory_not_last_output(self):
        # First p returns A/B and clears the flag; second p returns '?'
        # for both. Comparing only the final output would wrongly merge.
        learner = MealyLearner(
            HiddenSul(clear_on_p=True),
            AlphabetAbstraction(["a", "b", "p"]),
            state_identity="snapshot_guided", seed_suffixes=[("p", "p")])
        h = learner.hypothesis()
        self.assertEqual(len(h["states"]), 3)
        self.assertTrue(h["snapshot_collisions"])

    def test_merge_checks_successor_consistency_and_grows_pi(self):
        learner = MealyLearner(
            DeepHiddenSul(), AlphabetAbstraction(["a", "c", "p"]),
            state_identity="snapshot_guided", seed_suffixes=[("p",)])
        h = learner.hypothesis()
        self.assertGreater(len(h["states"]), 1)
        self.assertTrue(any(c["pi"] == ["c", "p"]
                            for c in h["snapshot_collisions"]))

    def test_empty_probe_set_cannot_split_on_snapshot_alone(self):
        learner = MealyLearner(
            GuidedSul(), AlphabetAbstraction(["a", "b"]),
            state_identity="snapshot_guided")
        h = learner.hypothesis()
        self.assertEqual(len(h["states"]), 1)

    def test_strict_fingerprint_infrastructure_error_is_not_a_class(self):
        class BrokenSul(GuidedSul):
            fingerprint_errors_fatal = True

            def symbol_fingerprint(self, symbol, prefix=()):
                raise FileNotFoundError("llvm-symbolizer")

        learner = MealyLearner(
            BrokenSul(), AlphabetAbstraction(["a", "b"]),
            state_identity="snapshot_guided")
        with self.assertRaises(FileNotFoundError):
            learner.hypothesis()

    def test_legacy_sigma_comparator_remains_available(self):
        learner = MealyLearner(
            GuidedSul(), AlphabetAbstraction(["a", "b", "p"]),
            state_identity="sigma", seed_suffixes=[("p",)])
        h = learner.hypothesis()
        self.assertGreater(len(h["states"]), 1)
        self.assertEqual(h["state_identity"], "sigma")


if __name__ == "__main__":
    unittest.main()
