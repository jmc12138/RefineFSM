"""End-to-end tests for Algorithm 1 + Algorithm 2 on ToyFields.

The planted ground truth:

- ``sig_alg`` at (q1, finished): class 0..4 authenticates (0..3 are
  illegal but accepted — the missing-guard bug), class 5..255 alerts.
  RFC legal is {4}.  Algorithm 1 does NOT create a new symbol for 0..3
  (they behave like the baseline); the compliance set solver exposes the
  enlarged normal set.
- ``record_type`` at (q1, finished): class 20..24 is processed, the rest
  is silently ignored (no alert, no state change).
- A new ``msg_type`` class (e.g. close from q0) becomes a representative
  symbol because it changes the state differently from the baseline.
"""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "targets", "demo_toyfields"))

import toyfields  # noqa: E402
from refinefsm.paper.alphabuild import AlphabetBuilder  # noqa: E402


def build(**kw):
    target = toyfields.ToyFieldsTarget()
    builder = AlphabetBuilder(target, partition_max_probes=256,
                              n_random=1, n_multi=1, **kw)
    return target, builder, builder.run()


class TestToyFieldsBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.builder, cls.result = build(
            solve_all_fields=True)

    def partition(self, q, alpha, field):
        for p in self.result.partitions:
            if (p.q, p.alpha, p.field) == (q, alpha, field):
                return p
        self.fail(f"no partition {q}/{alpha}/{field}")

    def test_sigma_pre(self):
        self.assertEqual(self.result.restore_modes["q1"], "snapshot")
        self.assertEqual(self.target.sigma_pre("q0"), "0000")
        self.assertEqual(self.target.sigma_pre("q1"), "0100")

    def test_bug_set_is_enlarged_normal_class(self):
        p = self.partition("q1", "finished", "sig_alg")
        normal = [s for s in p.sets if s.signature.out == "connected"]
        alert = [s for s in p.sets if s.signature.out == "alert"]
        self.assertEqual(len(normal), 1)
        self.assertEqual(normal[0].intervals, ((0, 4),))
        self.assertEqual(normal[0].representative, 3)  # illegal witness
        self.assertTrue(normal[0].contains(3))
        self.assertEqual(alert[0].intervals, ((5, 255),))
        # The field's RFC-legal set is only {4}; 0..3 ride the normal class.
        spec = self.builder.adapter.message_model("finished").field(
            "sig_alg")
        self.assertEqual(spec.legal_values(), (4,))
        self.assertFalse(spec.is_legal(3))

    def test_silent_record_type_set(self):
        p = self.partition("q1", "finished", "record_type")
        silent = [s for s in p.sets if s.signature.out == "silent"][0]
        normal = [s for s in p.sets if s.signature.out == "connected"][0]
        self.assertEqual(silent.intervals, ((0, 19), (25, 255)))
        self.assertEqual(silent.representative, 19)
        self.assertEqual(normal.intervals, ((20, 24),))

    def test_symbols_admitted_for_new_classes(self):
        syms = self.result.symbols
        self.assertTrue(syms)
        self.assertTrue(any(s.field == "msg_type" for s in syms))
        # Illegal sig_alg rides the baseline class; no sig_alg symbol is
        # admitted by Algorithm 1 (the compliance set solver covers it).
        self.assertFalse(any(s.field == "sig_alg" for s in syms))

    def test_b_records_are_complete(self):
        self.assertGreater(len(self.result.b_records), 0)
        for rec in list(self.result.b_records)[:50]:
            self.assertEqual(len(rec.m_prime_hex), 2 * toyfields.WIRE_LEN)
            self.assertIn(rec.probe_kind, ("fuzz", "isolate", "partition"))
            self.assertTrue(rec.q.startswith("q"))
            self.assertTrue(rec.sigma_pre)
            self.assertTrue(rec.sigma_m)

    def test_all_partition_sets_have_domain_coverage(self):
        for p in self.result.partitions:
            covered = sorted(v for s in p.sets for a, b in s.intervals
                             for v in (a, b))
            self.assertEqual(covered[0], p.domain[0])
            self.assertEqual(covered[-1], p.domain[1])
            for s in p.sets:
                self.assertIn(s.confidence,
                              ("exact", "bounded", "sampled_only",
                               "aar_split", "rfc"))

    def test_builder_deterministic(self):
        _t2, _b2, r2 = build(solve_all_fields=False,
                             compliance_fields=(("finished", "sig_alg"),))
        _t3, _b3, r3 = build(solve_all_fields=False,
                             compliance_fields=(("finished", "sig_alg"),))
        self.assertEqual([s.to_dict() for s in r2.symbols],
                         [s.to_dict() for s in r3.symbols])
        self.assertEqual([p.to_dict() for p in r2.partitions],
                         [p.to_dict() for p in r3.partitions])
        self.assertEqual(r2.probes, r3.probes)

    def test_compliance_fields_limited(self):
        _t, _b, r = build(solve_all_fields=False,
                          compliance_fields=(("finished", "sig_alg"),))
        keys = {(p.q, p.alpha, p.field) for p in r.partitions}
        self.assertIn(("q1", "finished", "sig_alg"), keys)
        self.assertNotIn(("q1", "finished", "record_type"), keys)


class TestToyFieldsSul(unittest.TestCase):
    def test_sequence_observations(self):
        names = ["clienthello", "finished", "appdata"]
        symbols = {n: toyfields.base_wire(n) for n in names}
        sul = toyfields.ToyFieldsSul(symbols)
        obs = sul.run_sequence(names)
        self.assertEqual([o["out"] for o in obs],
                         ["server_hello", "connected", "data"])
        self.assertEqual(obs[-1]["var"], "0201")

    def test_representative_wire(self):
        target = toyfields.ToyFieldsTarget()
        symbols = {a: toyfields.base_wire(a) for a in toyfields.ALPHAS}
        sul = toyfields.ToyFieldsSul(symbols)
        bad = toyfields.message_model("finished").with_override("sig_alg", 5)
        symbols["rej"] = bad
        sul.symbols = symbols
        obs = sul.run_sequence(["clienthello", "rej"])
        self.assertEqual(obs[-1]["out"], "alert")
        self.assertEqual(obs[-1]["var"], "0100")


if __name__ == "__main__":
    unittest.main()
