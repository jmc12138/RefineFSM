"""End-to-end M1 gate: Algorithm 1/2 → paper L* → compliance on ToyFields."""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "targets", "demo_toyfields"))

import toyfields  # noqa: E402
from refinefsm.paper.alphabuild import AlphabetBuilder  # noqa: E402
from refinefsm.paper.compliance import (ComplianceChecker,  # noqa: E402
                                        FieldRule, RulePack)
from refinefsm.paper.learn import PaperLStar  # noqa: E402


class TestPaperPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = toyfields.ToyFieldsTarget()
        cls.builder = AlphabetBuilder(
            cls.target, partition_max_probes=256, n_random=1, n_multi=1,
            solve_all_fields=True)
        cls.alpha = cls.builder.run()
        cls.names = list(cls.alpha.sigma0) + [
            s.name for s in cls.alpha.symbols]
        cls.sul = cls.target.learning_sul(cls.names)
        cls.pipe = PaperLStar(
            cls.sul, cls.names, conformance_depth=2,
            conformance_max_words=5000, max_runs=500000)
        cls.learned = cls.pipe.learn()

    def test_learning_completes_clean(self):
        self.assertEqual(self.learned["status"], "complete",
                         self.learned.get("history"))
        self.assertTrue(self.learned["conformance"]["clean"],
                        self.learned["conformance"])
        self.assertEqual(
            self.learned["hypothesis"]["state_identity"], "paper")

    def test_five_sigma_states(self):
        h = self.learned["hypothesis"]
        # START(00,0), HANDSHAKE(01,0), CONNECTED(02,1),
        # CLOSED-before-auth(03,0), CLOSED-after-auth(03,1).
        self.assertEqual(len(h["states"]), 5)
        self.assertGreaterEqual(h["e_zero"], 1 + len(self.names))

    def test_representatives_in_alphabet(self):
        h = self.learned["hypothesis"]
        members = {m for ms in h["alphabet"].values() for m in ms}
        for s in self.alpha.symbols:
            self.assertIn(s.name, members)

    def test_learned_machine_has_normal_transitions(self):
        h = self.learned["hypothesis"]
        outputs = " ".join(str(e["output"]) for e in h["edges"])
        self.assertIn("server_hello", outputs)
        self.assertIn("connected", outputs)
        self.assertIn("data", outputs)

    def test_compliance_on_real_sets(self):
        pack = RulePack(protocol="toyfields", field_rules=(
            FieldRule(id="rectype", protocol="toyfields",
                      field="record_type", legal=((20, 24),),
                      required_alert="alert"),
            FieldRule(id="sigalg", protocol="toyfields",
                      field="sig_alg", legal=((4, 4),),
                      required_alert="alert"),
        ))
        checker = ComplianceChecker(pack, target="toyfields")
        findings = checker.check_records(self.alpha.b_records,
                                         self.alpha.partitions)
        vs = [f for f in findings if f.verdict == "violation"]
        rules = {f.rule_id for f in vs}
        self.assertIn("rectype", rules)
        self.assertIn("sigalg", rules)
        # Findings are set-scoped, not value-scoped.
        for f in vs:
            self.assertTrue(f.illegal_scope)
            self.assertIn("probe_record", f.evidence)


if __name__ == "__main__":
    unittest.main()
