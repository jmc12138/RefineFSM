"""NuSMV parse smoke test (backlog 3.5): the exported module must load under
a strict parser for the grammar ``export_nuxmv`` emits. nuXmv itself is
registration-gated, so this is a PARSE gate, not a model-checking run — the
verify script runs ``scripts/check_smv.py`` over every fresh run's
``nuxmv/model.smv``; these tests pin the checker itself (positive on a real
export, negatives on each leakage class it exists to catch)."""

import os
import subprocess
import sys
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))
sys.path.insert(0, PROJECT)

from refinefsm.counterexample import export_nuxmv  # noqa: E402
from refinefsm.ir import Model, Transition  # noqa: E402
from scripts.check_smv import check_smv_text, main as check_main  # noqa: E402


def _model() -> Model:
    """Covers the full emitted grammar surface: bool/int/enum variables,
    an in-membership guard, a not-guard, set/add/copy updates, and a real
    target state (next(phase) = S)."""
    m = Model(
        version=1, initial_state="START",
        variables={
            "phase": {"type": "string", "initial": "START",
                      "domain": ["START", "CONNECTED", "CLOSED"]},
            "authenticated": {"type": "bool", "initial": False,
                              "domain": [True, False]},
            "attempts": {"type": "int", "initial": 0,
                         "domain": [0, 1, 2, 3]},
        },
        input_fields={
            "reason": {"domain": ["short", "bad_type", "over_max"],
                       "events": ["InvalidRecord"]},
            "ctype": {"domain": [1, 2, 8], "events": []},
        },
    )
    m.transitions.append(
        Transition(source_state="*", input_event="InvalidRecord",
                   guard={"field": "reason", "op": "==", "value": "over_max"},
                   target_state="*", trace_id="t1",
                   variable_updates={"attempts": {"add": 1},
                                     "authenticated": {"set": True}}))
    m.transitions.append(
        Transition(source_state="*", input_event="InvalidRecord",
                   guard={"not": {"field": "ctype", "op": "in",
                                  "value": [1, 2]}},
                   target_state="CLOSED", trace_id="t2"))
    m.transitions.append(
        Transition(source_state="*", input_event="InvalidRecord",
                   guard=None, target_state="*", trace_id="t3",
                   variable_updates={"authenticated": {"copy": "authenticated"}}))
    return m


class TestSmvParseSmoke(unittest.TestCase):
    def setUp(self):
        self.text = export_nuxmv(_model())

    def test_real_export_parses_clean(self):
        self.assertEqual(check_smv_text(self.text), [])

    def test_negative_int_range_parses(self):
        # the demo targets' synthetic int domain [-1,0,1,2,3,1000] exports
        # as -1..1000 — legal SMV; the first verify-script run of the parse
        # gate caught the checker rejecting it (too-strict range regex)
        m = _model()
        m.variables["epoch"] = {"type": "int", "initial": 0,
                                "domain": [-1, 0, 1, 2, 3, 1000]}
        text = export_nuxmv(m)
        self.assertIn("epoch : -1..1000;", text)
        self.assertEqual(check_smv_text(text), [])

    def test_unset_domain_leakage_is_flagged(self):
        # the documented limitation, made executable: an `unset`-typed
        # variable exports {None} — a Python literal no SMV tool accepts
        m = _model()
        m.variables["session"] = {"type": "unset", "initial": None,
                                  "domain": [None]}
        errors = check_smv_text(export_nuxmv(m))
        self.assertTrue(any("None" in e and "session" in e for e in errors),
                        errors)

    def test_undeclared_symbol_is_flagged(self):
        # rename the field ONLY inside the TRANS reference — the VAR
        # declaration keeps the real name, so the guard now names a symbol
        # nothing declared (the class content tests cannot see)
        bad = "\n".join(
            l.replace("input_reason", "input_typo")
            if l.strip().startswith("(input_event") else l
            for l in self.text.splitlines())
        errors = check_smv_text(bad)
        self.assertTrue(any("input_typo" in e for e in errors), errors)

    def test_init_of_undeclared_symbol_is_flagged(self):
        bad = self.text.replace("init(attempts)", "init(counters)")
        errors = check_smv_text(bad)
        self.assertTrue(any("counters" in e for e in errors), errors)

    def test_unbalanced_parens_are_flagged(self):
        bad = self.text.replace("(input_event = InvalidRecord) -> (",
                                "(input_event = InvalidRecord) -> ((")
        self.assertTrue(any("unbalanced" in e for e in check_smv_text(bad)))

    def test_events_without_trans_are_flagged(self):
        # the input_event domain is non-empty but every TRANS was dropped
        # (a run that lost its transitions in export must not pass silently)
        bad = "\n".join(l for l in self.text.splitlines()
                        if l.strip() != "TRANS"
                        and not l.strip().startswith("(input_event"))
        self.assertTrue(any("no TRANS" in e for e in check_smv_text(bad)))

    def test_module_header_is_required(self):
        bad = "\n".join(self.text.splitlines()[1:])
        self.assertTrue(any("MODULE main" in e for e in check_smv_text(bad)))


class TestCheckSmvCLI(unittest.TestCase):
    def test_cli_exit_codes(self):
        # clean export -> 0; a leaked {None} domain -> 1, with the file named;
        # --root with no exports under it -> honest no-op, not a pass-shaped lie
        import tempfile
        good_text = export_nuxmv(_model())
        with tempfile.TemporaryDirectory() as td:
            good = os.path.join(td, "good.smv")
            with open(good, "w", encoding="utf-8") as fh:
                fh.write(good_text)
            self.assertEqual(check_main([good]), 0)
            bad = os.path.join(td, "bad.smv")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write(good_text.replace(
                    "attempts : 0..3;", "attempts : {None};"))
            self.assertEqual(check_main([bad]), 1)
            empty_root = os.path.join(td, "empty")
            os.makedirs(empty_root)
            self.assertEqual(check_main(["--root", empty_root]), 0)


if __name__ == "__main__":
    unittest.main()
