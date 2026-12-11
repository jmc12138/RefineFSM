"""Unit tests for the deterministic triage rules (doc 6.4) - the paper's key
mechanism - plus code-index facts the rules rely on."""

import os
import sys
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from refinefsm.classifier import Classifier, persistent_variables  # noqa: E402
from refinefsm.code_index import PythonCodeIndexer  # noqa: E402
from refinefsm.ir import Counterexample, PredicateEngine, eval_pred, pred_to_str  # noqa: E402
from refinefsm.model_builder import normalize_condition  # noqa: E402
from refinefsm.property_engine import PropertyInstance  # noqa: E402


class TestNormalizeCondition(unittest.TestCase):
    def setUp(self):
        self.fields = {"ctype": "ctype"}
        self.vars = {"closed", "phase", "authenticated"}

    def test_carrier_eq(self):
        p = normalize_condition("ctype == 8", self.fields, self.vars)
        self.assertEqual(p, [{"field": "ctype", "op": "==", "value": 8}])

    def test_carrier_in(self):
        p = normalize_condition("ctype in (8, 1, 2)", self.fields, self.vars)
        self.assertEqual(p, [{"field": "ctype", "op": "in", "value": [8, 1, 2]}])

    def test_var_forms(self):
        self.assertEqual(normalize_condition("closed", self.fields, self.vars),
                         [{"var": "closed", "op": "==", "value": True}])
        # both negation renderings are accepted; they are semantically equal
        self.assertEqual(normalize_condition("!(closed)", self.fields, self.vars),
                         [{"var": "closed", "op": "==", "value": False}])
        self.assertEqual(normalize_condition("not closed", self.fields, self.vars),
                         [{"var": "closed", "op": "==", "value": False}])
        p = normalize_condition("phase == 'HANDSHAKE'", self.fields, self.vars)
        self.assertEqual(p, [{"var": "phase", "op": "==", "value": "HANDSHAKE"}])

    def test_conjunction_split(self):
        p = normalize_condition("ctype == 2 and phase == 'HANDSHAKE'", self.fields, self.vars)
        self.assertEqual(len(p), 2)
        self.assertIn({"field": "ctype", "op": "==", "value": 2}, p)
        self.assertIn({"var": "phase", "op": "==", "value": "HANDSHAKE"}, p)

    def test_none_condition_skipped(self):
        self.assertEqual(normalize_condition("err is not None", self.fields, self.vars), [])


class TestCodeIndexFacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = PythonCodeIndexer().index_file(
            os.path.join(PROJECT, "targets", "demo_toytls", "toytls.py"),
            "handle_record", 2)

    def test_scope(self):
        self.assertIn("handle_record", self.index.functions)
        self.assertIn("parse_record_header", self.index.functions)
        self.assertIn("__init__", self.index.functions)
        self.assertNotIn("not_indexed_fn", self.index.functions)

    def test_init_constants(self):
        init = self.index.functions["__init__"]
        self.assertEqual(init.constants.get("phase"), "START")
        self.assertIs(init.constants.get("closed"), False)
        self.assertIs(init.constants.get("authenticated"), False)
        self.assertEqual(init.constants.get("epoch"), 0)

    def test_updates_folded(self):
        entry = self.index.functions["handle_record"]
        close_updates = [u for u in
                         [x for br in entry.branches for x in br.updates]
                         if u[0] == "phase"]
        values = {u[2] for u in close_updates}
        self.assertIn("CLOSED", values)
        self.assertIn("HANDSHAKE", values)
        self.assertIn("CONNECTED", values)

    def test_fallthrough_guards(self):
        """The app-data branch sits after the closed-branch which returns on
        all paths: its enclosing guard must contain the closed==False form."""
        entry = self.index.functions["handle_record"]
        appdata = [br for br in entry.branches if br.condition == "ctype == 8"]
        self.assertEqual(len(appdata), 1)
        br = appdata[0]
        self.assertTrue(any("closed" in enc for enc in br.enclosing),
                        f"enclosing: {br.enclosing}")
        # the closed-branch KeyUpdate case has closed==True enclosing
        closed_ku = [br for br in entry.branches
                     if br.condition == "ctype == 16" and any(e == "closed" for e in br.enclosing)]
        self.assertEqual(len(closed_ku), 1)

    def test_persistent_variables(self):
        pers = persistent_variables(self.index)
        for v in ("closed", "authenticated", "phase", "epoch"):
            self.assertIn(v, pers)


def _make_classifier(**kw):
    from refinefsm.repo_adapter import TargetConfig

    index = PythonCodeIndexer().index_file(
        os.path.join(PROJECT, "targets", "demo_toytls", "toytls.py"),
        "handle_record", 2)
    variables = {
        "closed": {"type": "bool", "initial": False, "domain": [True, False]},
        "authenticated": {"type": "bool", "initial": False, "domain": [True, False]},
        "phase": {"type": "string", "initial": "START",
                  "domain": ["START", "HANDSHAKE", "CONNECTED", "CLOSED"]},
        "epoch": {"type": "int", "initial": 0, "domain": [0, 1, 2, 3]},
    }
    model = type("M", (), {"variables": variables})()
    engine = PredicateEngine(variables, {"ctype": {"domain": [1, 2, 8, 16, 32], "events": []}})
    return Classifier(model, index, engine, **kw)


def _cex(locations, path=None):
    return Counterexample(
        id="t", property_id="p", kind="probe",
        events=[{"event": "E", "fields": {}}],
        path=path or [],
        source_locations=locations,
    )


class TestTriage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cls = _make_classifier()
        f = os.path.join(PROJECT, "targets", "demo_toytls", "toytls.py").replace("\\", "/")
        cls.loc_err = f"{f}:handle_record:73"        # if err is not None (reject)
        cls.loc_appdata = f"{f}:handle_record:98"    # ctype == 8 (no auth check)
        cls.loc_close_ku = f"{f}:handle_record:78"   # ctype == 16 under closed
        cls.prop_auth = PropertyInstance(
            id="p1", rfc="r", statement="", event="ApplicationData",
            forbid_outputs=["data_processed"],
            require_guard={"var": "authenticated", "op": "==", "value": True})

    def test_persistent_data_property_requires_predicate(self):
        """THE triage decision under test: a difference governed by a missing
        persistent predicate is persistent-data (refinement), not local."""
        cex = _cex([self.loc_appdata])
        res = self.cls.classify(cex, self.prop_auth, ["data_processed"])
        self.assertEqual(res.category, "persistent-data")
        self.assertIn("authenticated", res.persistent_vars)
        self.assertTrue(res.evidence)

    def test_local_return_same_region_uniform_caller(self):
        cex = _cex([self.loc_err])
        res = self.cls.classify(cex, None, ["rejected"])
        self.assertEqual(res.category, "local-return")
        self.assertFalse(res.caller_flow_differs)

    def test_local_return_flagged_when_flow_differs(self):
        cex = _cex([self.loc_err])
        res = self.cls.classify(cex, None, ["data_processed"])
        self.assertEqual(res.category, "local-return")
        self.assertTrue(res.caller_flow_differs,
                        "an accepted-forbidden probe must flag the differing caller flow")

    def test_persistent_data_branch_writes(self):
        prop = PropertyInstance(id="p2", rfc="r", statement="", event="CloseNotify",
                                forbid_outputs=["close_notify_sent"])
        cex = _cex([self.loc_close_ku])
        res = self.cls.classify(cex, prop, ["key_updated"])
        # the mapped branch is inside `if self.closed:` with no own writes and
        # no property predicate: falls to region rules; single mapped branch in
        # handle_record -> local-return region with differing flow
        self.assertIn(res.category, ("local-return", "persistent-data"))

    def test_mapping_environment(self):
        cex = _cex([])
        res = self.cls.classify(cex, None, ["rejected"])
        self.assertEqual(res.category, "mapping-environment")


class TestTriageVocabularyFromConfig(unittest.TestCase):
    """The triage vocabulary (phase variable, reject-class outputs, emitter
    prefixes) is target config flowing through the classifier/indexer - not
    hardcoded engine constants. A second target may name its phase variable
    ``stage`` or treat different outputs as the reject class."""

    def test_reject_outputs_configurable(self):
        f = os.path.join(PROJECT, "targets", "demo_toytls", "toytls.py").replace("\\", "/")
        cex = _cex([f"{f}:handle_record:73"])
        default = _make_classifier()
        self.assertTrue(default.classify(cex, None, ["data_processed"]).caller_flow_differs)
        # a target whose caller treats data_processed uniformly with rejects
        custom = _make_classifier(
            reject_outputs=["rejected", "ignored", "reject", "ignore", "data_processed"])
        res = custom.classify(cex, None, ["data_processed"])
        self.assertFalse(res.caller_flow_differs)

    def test_phase_var_configurable(self):
        branch = type("B", (), {"updates": [("stage", "set", "A"), ("stage", "set", "B")]})()
        self.assertTrue(_make_classifier(phase_var="stage")._spans_phases([("fn", branch)]))
        # the same updates are not phase writes under the default vocabulary
        self.assertFalse(_make_classifier()._spans_phases([("fn", branch)]))

    def test_emitter_prefixes_configurable(self):
        target = os.path.join(PROJECT, "targets", "demo_toytls", "toytls.py")
        without_ignore = PythonCodeIndexer(
            emitter_prefixes=("reject", "send", "process", "accept", "key_", "close", "emit"),
        ).index_file(target, "handle_record", 2)
        with_default = PythonCodeIndexer().index_file(target, "handle_record", 2)

        def direct_outputs(index):
            return {o for br in index.functions["handle_record"].branches
                    for o in br.direct_outputs}

        # a target whose vocabulary does not treat ignore_* as emitters loses
        # the ignore calls from the index's output facts; reject stays (control)
        self.assertNotIn("ignore", direct_outputs(without_ignore))
        self.assertIn("ignore", direct_outputs(with_default))
        self.assertIn("reject", direct_outputs(without_ignore))


if __name__ == "__main__":
    unittest.main()
