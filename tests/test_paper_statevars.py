"""Unit tests for §5.1 V_state acquisition (extraction/LLM/verification)."""

import os
import sys
import tempfile
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "targets", "demo_toyfields"))

import toyfields  # noqa: E402
from refinefsm.paper.statevars import (CSourceExtractor,  # noqa: E402
                                       Extraction, PySourceExtractor,
                                       SelectionResult,
                                       StateVariableSelector,
                                       VStateVerifier, build_funnel,
                                       CandidateField)

CSRC = r"""
struct Session {
    int phase;
    int authenticated;
    char buf[16];
    int counter;
};

static struct Session global_session;

static int recv_packet(struct Session *s, unsigned char *data) {
    if (s->phase == 2) {
        s->authenticated = 1;
    }
    return 0;
}

static int handle_finished(struct Session *s) {
    if (s->phase == 1) {
        s->phase = 2;
        s->authenticated = 1;
    }
    return s->counter;
}

int dispatch(struct Session *s, int msg_type) {
    switch (msg_type) {
        case 2: return handle_finished(s);
        default: return recv_packet(s, 0);
    }
}
"""

PYSRC = '''
class Connection:
    def __init__(self):
        self.phase = 0
        self.authenticated = False
        self._kexinit_sent = False
        self._buf = b""

    def data_received(self, packet_type, data):
        if self.phase == 1 and packet_type == 2:
            self.phase = 2
            self.authenticated = True
        return self.phase
'''


class FakeBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def complete_json(self, template_id, payload):
        self.calls += 1
        return self.responses[(self.calls - 1) % len(self.responses)]


class TestCExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fd, cls.path = tempfile.mkstemp(suffix=".c")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(CSRC)
        cls.ext = CSourceExtractor("toyc", cls.path,
                                   entry_points=("recv_packet",)).run()

    @classmethod
    def tearDownClass(cls):
        os.unlink(cls.path)

    def test_candidates(self):
        ids = {c.id for c in self.ext.candidates}
        self.assertIn("Session.phase", ids)
        self.assertIn("Session.authenticated", ids)
        self.assertIn("Session.buf", ids)
        self.assertIn("global_session", ids)
        self.assertGreaterEqual(self.ext.raw_count, 5)

    def test_reads_writes_gates(self):
        by = self.ext.by_id()
        self.assertIn("handle_finished", by["Session.phase"].gates)
        self.assertIn("handle_finished",
                      by["Session.authenticated"].writes)
        self.assertIn("recv_packet", by["Session.phase"].reads)

    def test_dispatch_summary(self):
        funcs = {d.function for d in self.ext.dispatches}
        self.assertIn("handle_finished", funcs)
        self.assertIn("dispatch", funcs)
        self.assertIn("recv_packet", self.ext.entry_points)


class TestPyExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fd, cls.path = tempfile.mkstemp(suffix=".py")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(PYSRC)
        cls.ext = PySourceExtractor("toypy", cls.path,
                                    class_name="Connection").run()

    @classmethod
    def tearDownClass(cls):
        os.unlink(cls.path)

    def test_attributes(self):
        ids = {c.id for c in self.ext.candidates}
        self.assertIn("Connection.phase", ids)
        self.assertIn("Connection.authenticated", ids)
        self.assertIn("Connection._kexinit_sent", ids)

    def test_writes_and_gates(self):
        by = self.ext.by_id()
        self.assertIn("data_received",
                      by["Connection.authenticated"].writes)
        self.assertIn("data_received", by["Connection.phase"].gates)


class TestSelector(unittest.TestCase):
    def extraction(self):
        return Extraction(
            target="t", source_root="x",
            candidates=(
                CandidateField("S.phase", "S", "S.phase"),
                CandidateField("S.auth", "S", "S.auth"),
                CandidateField("S.buf", "S", "S.buf"),
                CandidateField("S.counter", "S", "S.counter"),
            ))

    def test_majority_and_unknown_ids(self):
        backend = FakeBackend([
            {"v_state": [{"id": "S.phase"}, {"id": "S.auth"},
                         {"id": "S.nope"}],
             "v_und": [{"id": "S.buf"}]},
            {"v_state": [{"id": "S.phase"}],
             "v_und": [{"id": "S.buf"}]},
            {"v_state": [{"id": "S.phase"}, {"id": "S.auth"}],
             "v_und": [{"id": "S.buf"}]},
        ])
        sel = StateVariableSelector(backend, repeats=3).select(
            self.extraction(), "toy", "server")
        self.assertEqual(sel.v_state, ("S.auth", "S.phase"))
        self.assertEqual(sel.v_und, ("S.buf",))
        self.assertEqual(len(sel.rejected), 1)  # S.counter only
        self.assertEqual(sel.rejected[0]["id"], "S.counter")
        self.assertTrue(sel.jaccard)
        self.assertNotIn("error", sel.to_dict())

    def test_backend_error_disclosed(self):
        class Boom:
            def complete_json(self, template_id, payload):
                raise RuntimeError("no net")
        sel = StateVariableSelector(Boom(), repeats=1).select(
            self.extraction())
        self.assertEqual(sel.v_state, ())
        self.assertTrue(sel.note.startswith("backend_error"))


class TestVerifier(unittest.TestCase):
    def verifier(self, flow, fields=("phase", "authenticated", "epoch")):
        return VStateVerifier(toyfields.ToyFieldsHarness(), flow, fields)

    def test_planted_ground_truth(self):
        res = self.verifier(
            ["clienthello", "finished", "keyupdate", "appdata"]).verify()
        self.assertEqual(res.v_state, ("phase",))
        self.assertIn("authenticated", res.v_non)
        self.assertIn("epoch", res.v_non)
        by = {v.field: v for v in res.fields}
        self.assertEqual(by["phase"].verdict, "causal")
        self.assertEqual(by["authenticated"].verdict, "no-effect")

    def test_counter_like_filter(self):
        flow = ["clienthello", "finished"] + ["keyupdate"] * 18
        res = self.verifier(flow).verify()
        by = {v.field: v for v in res.fields}
        self.assertEqual(by["epoch"].verdict, "counter-like")
        self.assertIn("epoch", res.v_und)
        self.assertNotIn("epoch", res.v_state)

    def test_absent_and_read_only(self):
        class RO(toyfields.ToyFieldsHarness):
            def set_state(self, name, value):
                if name == "phase":
                    return False
                return super().set_state(name, value)
        res = VStateVerifier(RO(), ["clienthello", "finished"],
                             ["phase", "missing"]).verify()
        by = {v.field: v for v in res.fields}
        self.assertEqual(by["missing"].verdict, "absent")
        self.assertEqual(by["phase"].verdict, "read-only")
        self.assertIn("phase", res.v_und)

    def test_funnel_truth_comparison(self):
        ext = Extraction(target="t", source_root="x", candidates=(
            CandidateField(f"f{i}", "S", f"f{i}") for i in range(10)))
        sel = SelectionResult("t", "server", ("phase",), (), (), 1)
        res = self.verifier(
            ["clienthello", "finished", "keyupdate"]).verify()
        funnel = build_funnel(ext, sel, res, truth=("phase", "extra"))
        self.assertEqual(funnel["raw_candidates"], 10)
        self.assertEqual(funnel["verified_state"], 1)
        self.assertEqual(funnel["matched"], ["phase"])
        self.assertEqual(funnel["missing"], ["extra"])
        self.assertEqual(funnel["extra"], [])


if __name__ == "__main__":
    unittest.main()
