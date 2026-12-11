"""Unit tests for the §5.4 compliance engine (set-scoped findings)."""

import json
import os
import sys
import tempfile
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "targets", "demo_toyfields"))

import toyfields  # noqa: E402
from refinefsm.paper.alphabuild import AlphabetBuilder  # noqa: E402
from refinefsm.paper.compliance import (ComplianceChecker,  # noqa: E402
                                        FieldRule, ReplayRule, RulePack,
                                        TransitionRule)


def build_result():
    target = toyfields.ToyFieldsTarget()
    builder = AlphabetBuilder(target, partition_max_probes=256,
                              n_random=0, n_multi=0,
                              solve_all_fields=True)
    return builder.run()


PACK = RulePack(
    protocol="toyfields",
    field_rules=(
        FieldRule(id="toy.rectype", protocol="toyfields",
                  field="record_type", legal=((20, 24),),
                  required_alert="alert",
                  clause={"document": "RFC 8446", "section": "5"}),
        FieldRule(id="toy.sigalg", protocol="toyfields",
                  field="sig_alg", legal=((4, 4),),
                  required_alert="alert",
                  clause={"document": "RFC 8446", "section": "4.4.2"}),
    ),
    transition_rules=(
        TransitionRule(id="toy.unsolicited", protocol="toyfields",
                       symbol="certificate",
                       precondition={
                           "server_sent_certificate_request": False},
                       clause={"document": "RFC 8446",
                               "section": "4.4.2"}),
    ),
    replay_rules=(
        ReplayRule(id="toy.replay", protocol="toyfields",
                   sequence=("ticket", "ch", "ed"), repeat=2,
                   expect="reject",
                   clause={"document": "RFC 8446", "section": "8.1"}),
    ),
)


class TestFieldFindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = build_result()
        cls.checker = ComplianceChecker(PACK, target="toyfields")
        cls.findings = cls.checker.check_records(
            cls.result.b_records, cls.result.partitions)

    def find(self, rule_id, verdict=None, q="q1", alpha="finished"):
        out = [f for f in self.findings if f.rule_id == rule_id
               and f.q == q and f.alpha == alpha]
        if verdict is not None:
            out = [f for f in out if f.verdict == verdict]
        return out

    def test_silent_record_type_is_violation_with_set_scope(self):
        vs = self.find("toy.rectype", "violation")
        self.assertEqual(len(vs), 1)
        f = vs[0]
        self.assertEqual(f.field, "record_type")
        self.assertEqual(f.illegal_scope, ((0, 19), (25, 255)))
        self.assertEqual(f.observed, "silent")
        self.assertIn("probe_record", f.evidence)
        self.assertEqual(f.clause["section"], "5")

    def test_enlarged_normal_sigalg_set_is_violation(self):
        vs = self.find("toy.sigalg", "violation")
        self.assertEqual(len(vs), 1)
        f = vs[0]
        self.assertEqual(f.illegal_scope, ((0, 3),))
        self.assertEqual(f.observed, "connected")
        # The illegal 0..3 ride the baseline normal class.
        self.assertEqual(f.representative, 3)

    def test_alerting_sigalg_class_is_compliant(self):
        cs = self.find("toy.sigalg", "compliant")
        self.assertEqual(len(cs), 1)
        self.assertEqual(cs[0].illegal_scope, ((5, 255),))
        self.assertEqual(cs[0].observed, "alert")

    def test_every_finding_has_clause(self):
        for f in self.findings:
            self.assertIsNotNone(f.clause, f.to_dict())

    def test_json_schema_is_plain(self):
        for f in self.findings:
            raw = json.dumps(f.to_dict())
            self.assertIn("verdict", raw)


class TestTransitionFindings(unittest.TestCase):
    def setUp(self):
        self.checker = ComplianceChecker(PACK, target="toyfields")
        self.hyp = {
            "states": ["q0", "q1"],
            "alphabet": {"c1": ["certificate"], "c2": ["finished"]},
            "edges": [{"from": "q0", "class": "c1", "to": "q1",
                       "output": "accepted"}],
        }

    def test_precondition_violation(self):
        fs = self.checker.check_machine(
            self.hyp,
            context_fn=lambda e: {"server_sent_certificate_request": True})
        vs = [f for f in fs if f.verdict == "violation"]
        self.assertEqual(len(vs), 1)
        self.assertEqual(vs[0].rule_id, "toy.unsolicited")
        self.assertIn("failed", vs[0].evidence)

    def test_precondition_ok(self):
        fs = self.checker.check_machine(
            self.hyp,
            context_fn=lambda e: {"server_sent_certificate_request": False})
        self.assertEqual([f for f in fs if f.verdict == "violation"], [])

    def test_symbol_absent_is_not_flagged(self):
        self.hyp["alphabet"] = {"c2": ["finished"]}
        fs = self.checker.check_machine(self.hyp)
        self.assertEqual(fs, [])

    def test_expression_form(self):
        pack = RulePack(protocol="toyfields", transition_rules=(
            TransitionRule(id="expr", protocol="toyfields",
                           symbol="certificate",
                           precondition={
                               "expr": "pha_requested == true"}),
        ))
        checker = ComplianceChecker(pack)
        fs = checker.check_machine(
            self.hyp, context_fn=lambda e: {"pha_requested": False})
        self.assertEqual(len(fs), 1)
        self.assertEqual(fs[0].verdict, "violation")


class TestReplayFindings(unittest.TestCase):
    class Good:
        def replay_scenario(self, rule):
            return {"observed": "reject", "attempts": rule.repeat}

    class Bad:
        def replay_scenario(self, rule):
            return {"observed": "accept", "attempts": rule.repeat}

    class NoneAdapter:
        pass

    def test_replay_violation(self):
        fs = ComplianceChecker(PACK).check_replay(self.Bad())
        self.assertEqual(fs[0].verdict, "violation")
        self.assertEqual(fs[0].observed, "accept")

    def test_replay_compliant(self):
        fs = ComplianceChecker(PACK).check_replay(self.Good())
        self.assertEqual(fs[0].verdict, "compliant")

    def test_replay_abstained(self):
        fs = ComplianceChecker(PACK).check_replay(self.NoneAdapter())
        self.assertEqual(fs[0].verdict, "abstained")


class TestPackLoading(unittest.TestCase):
    def test_json_load(self):
        raw = {
            "protocol": "toyfields",
            "field_rules": [{
                "id": "r1", "field": "record_type",
                "legal": [[20, 24]], "required_alert": "alert"}],
            "transition_rules": [{
                "id": "t1", "symbol": "certificate",
                "precondition": {"server_sent": False}}],
            "replay_rules": [{
                "id": "p1", "sequence": ["a", "b"], "repeat": 3,
                "expect": "reject"}],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as fh:
            json.dump(raw, fh)
            path = fh.name
        try:
            pack = RulePack.load(path)
        finally:
            os.unlink(path)
        self.assertEqual(pack.protocol, "toyfields")
        self.assertEqual(pack.field_rules[0].legal, ((20, 24),))
        self.assertEqual(pack.transition_rules[0].precondition,
                         {"server_sent": False})
        self.assertEqual(pack.replay_rules[0].repeat, 3)


if __name__ == "__main__":
    unittest.main()
