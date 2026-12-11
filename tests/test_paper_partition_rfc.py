"""Tests for the RFC-candidate-driven representative-set solving.

The user's method: the RFC/field model supplies the meaningful values
(enum members, length boundaries); Probe decides which values behave
differently; the represented set is the RFC category (legal enum set,
complement, length interval) -- not an arbitrary inferred interval.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.paper.messages import FieldSpec          # noqa: E402
from refinefsm.paper.partition import (Signature, rfc_candidates,
                                       rfc_solve)        # noqa: E402


def sig(label):
    return Signature(out=label, err="", sigma="")


class TestRfcCandidates(unittest.TestCase):
    def test_enum_candidates_are_meaningful_values(self):
        field = FieldSpec("record_type", 0, 1, kind="uint",
                          legal=((20, 23),))
        vals = rfc_candidates(field)
        for v in (20, 21, 22, 23):        # legal members
            self.assertIn(v, vals)
        for v in (19, 24, 0, 255):        # complement representatives
            self.assertIn(v, vals)
        self.assertNotIn(10, vals)        # not every 0..255 value

    def test_length_candidates_include_boundaries(self):
        field = FieldSpec("length", 0, 2, kind="uint")
        vals = rfc_candidates(field)
        for v in (0, 1, 65535, 16384, 16385):
            self.assertIn(v, vals)

    def test_synthetic_family_only_enumerates_members(self):
        field = FieldSpec("op_family", 0, 1,
                          legal=((0, 3),), synthetic=True)
        vals = rfc_candidates(field)
        self.assertEqual(vals, [0, 1, 2, 3])
        # No complement representatives (the adapter wraps values).
        self.assertNotIn(4, vals)
        self.assertNotIn(255, vals)

    def test_synthetic_family_set_covers_only_family(self):
        field = FieldSpec("op_family", 0, 1,
                          legal=((0, 3),), synthetic=True)

        def probe(v):
            return sig("a" if v < 2 else "b")

        res = rfc_solve(field, probe)
        by_sig = {s.signature.out: s for s in res.sets}
        self.assertEqual(by_sig["a"].intervals, ((0, 1),))
        self.assertEqual(by_sig["b"].intervals, ((2, 3),))
        self.assertEqual(res.domain, (0, 3))


class TestRfcSolve(unittest.TestCase):
    def test_legal_vs_complement(self):
        field = FieldSpec("record_type", 0, 1, kind="uint",
                          legal=((20, 23),))

        def probe(v):
            return sig("normal" if 20 <= v <= 23 else "silent")

        res = rfc_solve(field, probe)
        by_sig = {s.signature.out: s for s in res.sets}
        self.assertEqual(by_sig["normal"].intervals, ((20, 23),))
        self.assertEqual(by_sig["silent"].intervals,
                         ((0, 19), (24, 255)))
        self.assertEqual(by_sig["silent"].representative, 19)
        self.assertEqual(by_sig["normal"].confidence, "rfc")
        self.assertEqual(by_sig["silent"].confidence, "rfc")

    def test_illegal_value_in_baseline_class(self):
        # The exact paper scenario: illegal values fall into the normal set.
        field = FieldSpec("sig_alg", 0, 1, kind="enum",
                          enum=(("rsa", 1), ("ecdsa", 3)),
                          legal=((1, 3),))

        def probe(v):
            return sig("normal")

        res = rfc_solve(field, probe)
        self.assertEqual(len(res.sets), 1)
        self.assertEqual(res.sets[0].intervals, ((0, 255),))
        # The representative is an illegal boundary witness of the enlarged
        # class; the legal baseline value is still in the set.
        self.assertEqual(res.sets[0].representative, 0)
        self.assertTrue(res.sets[0].contains(1))

    def test_legal_interval_splits(self):
        field = FieldSpec("record_type", 0, 1, kind="uint",
                          legal=((20, 23),))

        def probe(v):
            if v in (20, 21):
                return sig("normal")
            if v in (22, 23):
                return sig("special")
            return sig("silent")

        res = rfc_solve(field, probe)
        by_sig = {s.signature.out: s for s in res.sets}
        self.assertEqual(by_sig["normal"].intervals, ((20, 21),))
        self.assertEqual(by_sig["special"].intervals, ((22, 23),))
        self.assertEqual(by_sig["silent"].intervals,
                         ((0, 19), (24, 255)))
        # All 20..23 are enumerated and probed, so the split is exact.
        self.assertEqual(by_sig["normal"].confidence, "rfc")

    def test_length_boundary_classes(self):
        field = FieldSpec("length", 0, 2, kind="uint")

        def probe(v):
            return sig("normal" if v <= 16384 else "overflow")

        res = rfc_solve(field, probe)
        by_sig = {s.signature.out: s for s in res.sets}
        normal = by_sig["normal"]
        over = by_sig["overflow"]
        self.assertTrue(any(a <= 0 and b >= 16384
                            for a, b in normal.intervals))
        self.assertTrue(any(a <= 16385 and b >= 65535
                            for a, b in over.intervals))
        self.assertEqual(normal.confidence, "bounded")
        self.assertEqual(over.confidence, "bounded")


if __name__ == "__main__":
    unittest.main()
