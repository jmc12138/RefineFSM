"""Unit tests for the IR predicate engine (doc stage 1)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from refinefsm.ir import (
    Counterexample,
    Model,
    PredicateEngine,
    apply_updates,
    eval_pred,
    pred_to_str,
)


VARS = {
    "closed": {"type": "bool", "initial": False, "domain": [True, False]},
    "authenticated": {"type": "bool", "initial": False, "domain": [True, False]},
    "phase": {"type": "string", "initial": "START",
              "domain": ["START", "HANDSHAKE", "CONNECTED", "CLOSED"]},
    "epoch": {"type": "int", "initial": 0, "domain": [0, 1, 2, 3]},
}
FIELDS = {"ctype": {"domain": [1, 2, 8], "events": []},
          "reason": {"domain": ["short", "bad_type"], "events": []}}


class TestPredicateEval(unittest.TestCase):
    def test_atoms(self):
        env = {"var:closed": True, "field:ctype": 8}
        self.assertTrue(eval_pred({"var": "closed", "op": "==", "value": True}, env))
        self.assertFalse(eval_pred({"var": "closed", "op": "==", "value": False}, env))
        self.assertTrue(eval_pred({"field": "ctype", "op": "==", "value": 8}, env))
        self.assertTrue(eval_pred({"field": "ctype", "op": "in", "value": [1, 8]}, env))
        self.assertFalse(eval_pred({"field": "ctype", "op": "==", "value": 1}, env))
        # unknown names are False, not errors
        self.assertFalse(eval_pred({"var": "nope", "op": "==", "value": 1}, env))
        self.assertTrue(eval_pred(None, env))

    def test_composite(self):
        env = {"var:closed": False, "var:phase": "HANDSHAKE"}
        p = {"and": [{"not": {"var": "closed", "op": "==", "value": True}},
                     {"var": "phase", "op": "==", "value": "HANDSHAKE"}]}
        self.assertTrue(eval_pred(p, env))
        env2 = {"var:closed": True, "var:phase": "HANDSHAKE"}
        self.assertFalse(eval_pred(p, env2))

    def test_render(self):
        self.assertEqual(pred_to_str(None), "true")
        s = pred_to_str({"and": [{"var": "closed", "op": "==", "value": False},
                                 {"field": "ctype", "op": "==", "value": 1}]})
        self.assertIn("closed == False", s)
        self.assertIn("in.ctype == 1", s)


class TestEngineEntailment(unittest.TestCase):
    def setUp(self):
        self.engine = PredicateEngine(VARS, FIELDS)

    def test_entails_true(self):
        g = {"var": "closed", "op": "==", "value": False}
        self.assertTrue(self.engine.entails(g, g))
        # not(closed) entails closed == False
        neg = {"not": {"var": "closed", "op": "==", "value": True}}
        self.assertTrue(self.engine.entails(neg, g) is True)
        # closed == True does NOT entail closed == False
        self.assertFalse(self.engine.entails(
            {"var": "closed", "op": "==", "value": True}, g))

    def test_entails_none_guard(self):
        # true does NOT entail closed == False (b is not a tautology)
        self.assertFalse(self.engine.entails(None, {"var": "closed", "op": "==", "value": False}))
        # true DOES entail a tautology over the declared domain
        taut = {"or": [{"var": "closed", "op": "==", "value": True},
                       {"var": "closed", "op": "==", "value": False}]}
        self.assertTrue(self.engine.entails(None, taut))

    def test_sat(self):
        self.assertTrue(self.engine.sat({"var": "epoch", "op": ">", "value": 1}))
        self.assertFalse(self.engine.sat({"and": [
            {"var": "closed", "op": "==", "value": True},
            {"var": "closed", "op": "==", "value": False}]}))
        # z3 or enumeration must agree on conjunctions
        p = {"and": [{"var": "phase", "op": "==", "value": "HANDSHAKE"},
                     {"var": "authenticated", "op": "==", "value": False}]}
        self.assertTrue(self.engine.sat(p))

    def test_updates(self):
        s = {"epoch": 2, "closed": False}
        s2 = apply_updates(s, {"epoch": {"add": 1}, "closed": {"set": True}})
        self.assertEqual(s2, {"epoch": 3, "closed": True})


class TestCounterexampleDedupe(unittest.TestCase):
    def test_dedupe_key_distinguishes_field_valuations(self):
        """Two valuations of the same event sequence are different traces;
        conflating them made the recheck replay the wrong valuation
        (reason=short instead of reason=over_max) and lose the defect."""
        a = Counterexample(id="a", property_id="p", kind="model-checker",
                           events=[{"event": "InvalidRecord", "fields": {"reason": "short"}}])
        b = Counterexample(id="b", property_id="p", kind="model-checker",
                           events=[{"event": "InvalidRecord", "fields": {"reason": "over_max"}}])
        self.assertNotEqual(a.dedupe(), b.dedupe())

    def test_dedupe_key_equal_for_identical_traces(self):
        a = Counterexample(id="a", property_id="p", kind="model-checker",
                           events=[{"event": "InvalidRecord", "fields": {"reason": "over_max"}}])
        b = Counterexample(id="b", property_id="p", kind="model-checker",
                           events=[{"event": "InvalidRecord", "fields": {"reason": "over_max"}}])
        self.assertEqual(a.dedupe(), b.dedupe())


class TestModelSerialize(unittest.TestCase):
    def test_clone_hash_chain(self):
        m = Model(version=0, initial_state="START", variables=VARS)
        m.version_hash = m.snapshot_hash()
        c = m.clone(1)
        self.assertEqual(c.version, 1)
        self.assertEqual(c.parent_version, 0)
        self.assertEqual(c.parent_hash, m.version_hash)
        # the hash chain makes lineage part of identity: the child of an
        # unchanged model still hashes differently than its parent, while two
        # clones of the same parent with the same content hash identically
        self.assertNotEqual(c.snapshot_hash(), m.snapshot_hash())
        self.assertEqual(c.snapshot_hash(), m.clone(1).snapshot_hash())
        from refinefsm.ir import Transition

        c.transitions.append(Transition(source_state="*", input_event="X", guard=None,
                                        target_state="*", trace_id="t1"))
        self.assertNotEqual(c.snapshot_hash(), m.clone(1).snapshot_hash())
        d = m.to_dict()
        self.assertIn("version_hash", d)
        self.assertIn("parent_hash", d)
        self.assertIn("variables", d)


if __name__ == "__main__":
    unittest.main()
