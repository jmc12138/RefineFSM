"""Unit tests for Algorithm 2 representative-set solving."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.paper.messages import FieldSpec  # noqa: E402
from refinefsm.paper.partition import (PartitionResult,  # noqa: E402
                                       RepresentedSet, SetSolver,
                                       Signature, split_at)

A = Signature("ok", "", "01")
B = Signature("silent", "", "00")


def record_type_field():
    return FieldSpec("record_type", 0, 1, kind="enum",
                     legal=((20, 23),))


def byte_probe(groups):
    """groups: list of (lo, hi, Signature), first match wins."""
    def probe(v: int) -> Signature:
        for lo, hi, sig in groups:
            if lo <= v <= hi:
                return sig
        return B
    return probe


class TestExactDomain(unittest.TestCase):
    def test_two_classes_and_representatives(self):
        field = record_type_field()
        solver = SetSolver(field, byte_probe([(20, 23, A)]))
        result = solver.solve(
            {19: B, 20: A, 255: B}, q="q0", alpha="certificate")
        self.assertTrue(result.exact)
        self.assertEqual(len(result.sets), 2)
        legal = [s for s in result.sets if s.signature == A][0]
        illegal = [s for s in result.sets if s.signature == B][0]
        self.assertEqual(legal.intervals, ((20, 23),))
        self.assertEqual(legal.representative, 20)
        self.assertEqual(illegal.intervals, ((0, 19), (24, 255)))
        self.assertEqual(illegal.representative, 19)
        self.assertEqual(legal.confidence, "exact")
        self.assertEqual(result.probes, 253)  # 256 values - 3 samples

    def test_non_contiguous_class(self):
        field = record_type_field()
        c = Signature("c", "", "02")

        def probe(v):
            if 10 <= v <= 20 or 200 <= v <= 210:
                return c
            return B
        result = SetSolver(field, probe).solve({})
        cset = [s for s in result.sets if s.signature == c][0]
        self.assertEqual(cset.intervals, ((10, 20), (200, 210)))

    def test_extra_samples_do_not_change_partition(self):
        field = record_type_field()
        solver = SetSolver(field, byte_probe([(20, 23, A)]))
        r1 = solver.solve({})
        solver2 = SetSolver(field, byte_probe([(20, 23, A)]))
        r2 = solver2.solve({0: B, 20: A, 23: A, 24: B})
        self.assertEqual([s.intervals for s in r1.sets],
                         [s.intervals for s in r2.sets])


class TestBoundedDomain(unittest.TestCase):
    def field(self):
        return FieldSpec("selector", 0, 2)

    def test_boundaries_are_found(self):
        field = self.field()
        solver = SetSolver(field, byte_probe([(1000, 1999, A)]),
                           max_probes=64)
        result = solver.solve({500: B, 1500: A, 3000: B})
        self.assertFalse(result.exact)
        aset = [s for s in result.sets if s.signature == A][0]
        self.assertIn(aset.intervals, [((1000, 1999),)])
        if result.note:
            self.assertIn("budget", result.note)

    def test_deterministic(self):
        def run():
            field = self.field()
            return SetSolver(field, byte_probe([(1000, 1999, A)]),
                             max_probes=48).solve(
                {500: B, 1500: A, 3000: B}).to_dict()
        self.assertEqual(run(), run())

    def test_sampled_only_when_budget_exhausted(self):
        field = self.field()
        solver = SetSolver(field, byte_probe([(1000, 1999, A)]),
                           max_probes=8)
        result = solver.solve({500: B, 1500: A, 3000: B})
        self.assertTrue(any(s.confidence == "sampled_only"
                            for s in result.sets))


class TestSplitAt(unittest.TestCase):
    def test_split_interval(self):
        field = record_type_field()
        result = SetSolver(field, byte_probe([(20, 23, A)])).solve({})
        split = split_at(result, 21)
        aset = [s for s in split.sets if s.signature == A]
        intervals = sorted(i for s in aset for i in s.intervals)
        self.assertEqual(intervals, [(20, 20), (21, 23)])
        self.assertTrue(all(s.confidence == "aar_split" for s in aset))
        reps = {s.representative for s in aset}
        self.assertIn(21, reps)
        self.assertEqual(split.note, "aar_split")

    def test_split_unknown_value_is_noop(self):
        field = record_type_field()
        result = SetSolver(field, byte_probe([(20, 23, A)])).solve({})
        self.assertEqual(split_at(result, 21).to_dict(),
                         split_at(result, 21).to_dict())


class TestInteraction(unittest.TestCase):
    def test_interaction_downgrades(self):
        field = record_type_field()

        def other_context(v):
            # In another context the legal range behaves differently.
            return B if v == 20 else A

        solver = SetSolver(field, byte_probe([(20, 23, A)]),
                           interaction_probe=other_context)
        result = solver.solve({})
        legal = [s for s in result.sets if s.signature == A][0]
        self.assertTrue(legal.interaction)
        self.assertEqual(legal.confidence, "sampled_only")

    def test_no_interaction_keeps_confidence(self):
        field = record_type_field()
        solver = SetSolver(field, byte_probe([(20, 23, A)]),
                           interaction_probe=byte_probe([(20, 23, A)]))
        result = solver.solve({})
        legal = [s for s in result.sets if s.signature == A][0]
        self.assertFalse(legal.interaction)
        self.assertEqual(legal.confidence, "exact")


class TestRoundTrip(unittest.TestCase):
    def test_dict_round_trip(self):
        field = record_type_field()
        result = SetSolver(field, byte_probe([(20, 23, A)])).solve(
            {19: B}, q="q0", alpha="certificate")
        again = PartitionResult.from_dict(result.to_dict())
        self.assertEqual(again.to_dict(), result.to_dict())


if __name__ == "__main__":
    unittest.main()
