"""SMV export (stage 3 export utility): every guard symbol must be declared,
copy updates must not be dropped, and overlapping same-event transitions must
surface as disjunctive TRANS (nondeterministic choice) instead of
silently-shadowed case arms or deadlocking conjoined constraints."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from refinefsm.counterexample import export_nuxmv  # noqa: E402
from refinefsm.ir import Model, Transition  # noqa: E402


def _model() -> Model:
    m = Model(
        version=3, initial_state="START",
        variables={
            "phase": {"type": "string", "initial": "START",
                      "domain": ["START", "CONNECTED", "CLOSED"]},
            "authenticated": {"type": "bool", "initial": False,
                              "domain": [True, False]},
            "seen": {"type": "bool", "initial": False, "domain": [True, False]},
        },
        input_fields={
            "reason": {"domain": ["short", "bad_type", "over_max"], "events": ["InvalidRecord"]},
            "ctype": {"domain": [1, 2, 8], "events": []},
        },
    )
    m.transitions.append(
        Transition(source_state="*", input_event="InvalidRecord",
                   guard={"field": "reason", "op": "==", "value": "over_max"},
                   target_state="*", trace_id="t1",
                   variable_updates={"seen": {"copy": "authenticated"}},
                   output_events=["data_processed"]))
    # overlapping: same event, unguarded -> must remain a separate conjunct
    m.transitions.append(
        Transition(source_state="*", input_event="InvalidRecord", guard=None,
                   target_state="CLOSED", trace_id="t2"))
    return m


class TestSmvExport(unittest.TestCase):
    def setUp(self):
        self.text = export_nuxmv(_model())

    def test_guard_fields_are_declared(self):
        # the guard references field reason -> declared input_reason with its
        # declared enum domain (previously: undeclared symbol input_reason)
        self.assertIn("input_reason : {short, bad_type, over_max};", self.text)
        # ctype is unreferenced by any guard -> not declared
        self.assertNotIn("input_ctype", self.text)

    def test_copy_updates_are_emitted(self):
        # copy updates were silently dropped; they constrain next-state too
        self.assertIn("next(seen) = authenticated", self.text)

    def test_no_case_shadowing(self):
        # a case arm would let the first matching transition silently shadow
        # the overlapping second one; one TRANS per transition would conjoin
        # them into intersecting next-state constraints (disagreeing updates
        # on an overlapping guard = deadlock). One TRANS per EVENT, with the
        # same-event transitions as disjuncts, encodes the checker's union of
        # successors instead
        self.assertNotIn("case", self.text.replace("input_event", ""))
        self.assertNotIn("esac", self.text)
        trans_lines = [l for l in self.text.splitlines() if l.strip().startswith("(input_event")]
        self.assertEqual(len(trans_lines), 1)  # one TRANS per input event
        line = trans_lines[0]
        self.assertIn("|", line)  # the two transitions are disjuncts
        self.assertIn("next(seen) = authenticated", line)  # t1's copy update
        self.assertIn("next(phase) = CLOSED", line)  # t2's target state

    def test_dead_guard_valuation_has_no_successor(self):
        # a valuation where every guard fails must make the consequent false
        # (no successor), not leave next() unconstrained (vacuous-implication
        # phantom successors); pin that on a guarded-only model - remove the
        # unguarded t2 so t1's guard is the sole disjunct
        m = _model()
        m.transitions = [t for t in m.transitions if t.trace_id == "t1"]
        text = export_nuxmv(m)
        trans = [l for l in text.splitlines() if l.strip().startswith("(input_event")][0]
        # guard lives INSIDE the disjunct consequent: (guard & updates), so a
        # failing guard falsifies the whole consequent
        self.assertRegex(trans, r"\(input_event = InvalidRecord\) -> \(\(input_reason = over_max")

    def test_variable_declarations(self):
        self.assertIn("authenticated : boolean;", self.text)
        self.assertIn("input_event : {InvalidRecord};", self.text)

    def test_undeclared_enum_guard_value_is_declared(self):
        # a negated branch guard can reference a carrier value NO event
        # carries (target #5: kind != "alert" leaks into every later branch
        # while only adesc-carrier events anchor alerts) - an undeclared
        # enum literal is an SMV parse error, so the declared enum must
        # union with the guard-referenced values
        m = Model(
            version=3, initial_state="S", variables={},
            input_fields={"kind": {"domain": ["abrupt"], "events": ["AbruptClose"]}},
        )
        m.transitions.append(Transition(
            source_state="*", input_event="Other",
            guard={"not": {"field": "kind", "op": "==", "value": "alert"}},
            target_state="*", trace_id="t1"))
        m.transitions.append(Transition(
            source_state="*", input_event="AbruptClose",
            guard={"field": "kind", "op": "==", "value": "abrupt"},
            target_state="*", trace_id="t2"))
        text = export_nuxmv(m)
        self.assertIn("input_kind : {abrupt, alert};", text)

    def test_negated_opaque_guard_is_dropped_not_false(self):
        # a guard stacked after an unparsable branch renders its negation as
        # another dropped atom - !(TRUE) = FALSE would make the whole
        # transition dead in the export while the internal checker
        # over-approximates the opaque atom to firing
        m = Model(
            version=3, initial_state="S",
            variables={"phase": {"type": "string", "initial": "S",
                                 "domain": ["S", "T"]}},
            input_fields={"kind": {"domain": ["abrupt", "alert"], "events": []}},
        )
        m.transitions.append(Transition(
            source_state="*", input_event="Deliver",
            guard={"and": [{"not": "opaque condition"},
                           {"field": "kind", "op": "==", "value": "abrupt"}]},
            target_state="T", trace_id="t1"))
        text = export_nuxmv(m)
        self.assertNotIn("!(TRUE", text)
        self.assertIn("input_kind = abrupt", text)
        self.assertIn("next(phase) = T", text)


if __name__ == "__main__":
    unittest.main()
