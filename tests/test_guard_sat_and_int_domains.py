"""apply_guard satisfiability/liveness + real int domains (backlog 3.3).

Two halves of one item:

- apply_guard conjoined the candidate guard onto every same-event transition
  with NO satisfiability check — feasibility had run on the candidate in
  isolation, which says nothing about the carrier guard it lands on. A live
  glm-5.1 run once produced ``closed==true ∧ closed==false`` this way and the
  transition silently stayed live. Now the conjoined guard is checked with
  the PredicateEngine over the declared domains: UNSAT transitions are marked
  ``dead-guard``, an event whose transitions ALL die is recorded as
  ``dead_event`` (liveness), and the pipeline's replay marking never
  overwrites the dead mark. Hash-safe by construction: validation_status is
  excluded from snapshot_hash, so the marking is observability, not identity.

- int persistent variables got the synthetic domain [-1,0,1,2,3,1000] with a
  placeholder note; a counter pruned exploration at the 4th increment. The
  indexer now collects comparison literals and augmented-assign steps, and
  the builder derives an evidence-based contiguous domain (initial +
  comparison bounds, counter window around the initial, truncation
  disclosed). This half is HASH-AFFECTING for the demo targets (their
  counters get [0..8]) — re-pinned deliberately with this batch.
"""

import os
import shutil
import sys
import tempfile
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from refinefsm.code_index import PythonCodeIndexer  # noqa: E402
from refinefsm.ir import EvidenceStore, Model, Transition  # noqa: E402
from refinefsm.model_builder import ModelBuilder, _derive_int_domain  # noqa: E402
from refinefsm.pipeline import _mark_applied_guard  # noqa: E402
from refinefsm.protocol_mapper import ProtocolMapper  # noqa: E402
from refinefsm.refiner import Refiner  # noqa: E402
from refinefsm.repo_adapter import TargetConfig  # noqa: E402

INT_FACTS_SOURCE = '''
class IntFacts:
    """Comparison + increment shapes the indexer must collect (3.3)."""

    def __init__(self):
        self.epoch = 0
        self.window = 5

    def handle(self, ctype):
        if ctype == 22:
            self.epoch += 1
            self.accept()
        if self.epoch >= 2:
            self.accept()
        if 3 < self.window:
            self.accept()
        if self.window == 5:
            self.accept()
'''

COUNTER_MODEL_SOURCE = '''
class CounterHarness:
    """Counter with no comparison evidence: domain = window around 0."""

    def __init__(self):
        self.phase = "START"
        self.epoch = 0

    def handle_record(self, ctype):
        if ctype == 22:
            self.epoch += 1
            self.accept_handshake()
'''


def _counter_target(entry_file):
    return TargetConfig(
        name="counter-pilot",
        protocol="TLS-record-layer",
        implementation="pilot",
        source_path=os.path.dirname(entry_file),
        entry_file=entry_file,
        entry_function="handle_record",
        scope_depth=2,
        input_field_vars={"ctype": "ctype"},
        phases=["START"],
        initial_phase="START",
        event_map=[
            {"name": "Handshake", "direction": "in", "category": "handshake",
             "rfc_clause": "RFC 5246 6.2.1", "carrier": {"var": "ctype", "value": 22}},
        ],
        event_map_outputs=[
            {"method": "accept_handshake", "event": "handshake_accepted",
             "observable": True},
        ],
    )


class TestIntFactCollection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="rfsm33_")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        path = os.path.join(cls.tmp, "intfacts.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(INT_FACTS_SOURCE)
        cls.index = PythonCodeIndexer(
            emitter_prefixes=("accept",)).index_file(path, "handle", 2)

    def test_compare_bounds_collected_left_and_flipped(self):
        entry = self.index.functions["handle"]
        self.assertIn(("epoch", "GtE", 2), entry.compare_bounds)   # self.epoch >= 2
        self.assertIn(("window", "Gt", 3), entry.compare_bounds)   # 3 < self.window
        self.assertIn(("window", "Eq", 5), entry.compare_bounds)   # self.window == 5

    def test_int_steps_collected(self):
        entry = self.index.functions["handle"]
        self.assertEqual(entry.int_steps, {"epoch": [1]})

    def test_init_contributes_no_int_facts(self):
        init = self.index.functions["__init__"]
        self.assertEqual(init.compare_bounds, [])
        self.assertEqual(init.int_steps, {})


class TestDeriveIntDomain(unittest.TestCase):
    def test_counter_only_gets_window(self):
        domain, note = _derive_int_domain("epoch", 0, [], [1])
        self.assertEqual(domain, list(range(0, 9)))
        self.assertIn("counter window", note)

    def test_negative_step_window(self):
        domain, _ = _derive_int_domain("budget", 8, [], [-1])
        self.assertEqual(domain, list(range(0, 9)))

    def test_bounds_only_contiguous(self):
        domain, note = _derive_int_domain("window", 0,
                                          [("GtE", 0), ("LtE", 5)], [])
        self.assertEqual(domain, [0, 1, 2, 3, 4, 5])
        self.assertIn("comparison bounds", note)

    def test_eq_bound_widens_interior(self):
        domain, _ = _derive_int_domain("tag", 0, [("Eq", 7)], [])
        self.assertEqual(domain, list(range(0, 8)))

    def test_wide_span_truncates_near_initial_disclosed(self):
        # span [0..1000]: the 16 values nearest the initial 0 are [0..15];
        # the far bound values (999, 1000) are dropped and the note says so
        domain, note = _derive_int_domain("len", 0, [("GtE", 0), ("LtE", 1000)], [])
        self.assertEqual(domain, list(range(0, 16)))
        self.assertNotIn(999, domain)
        self.assertNotIn(1000, domain)
        self.assertIn("truncated", note)

    def test_no_evidence_keeps_synthetic_placeholder(self):
        domain, note = _derive_int_domain("opaque", 3, [], [])
        self.assertEqual(domain, [-1, 0, 1, 2, 3, 1000])
        self.assertIn("synthetic int domain", note)


class TestCounterDomainThroughBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="rfsm33b_")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        path = os.path.join(cls.tmp, "counter.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(COUNTER_MODEL_SOURCE)
        target = _counter_target(path)
        index = PythonCodeIndexer(
            emitter_prefixes=("accept",)).index_file(
                target.entry_file, target.entry_function, target.scope_depth)
        evidence = EvidenceStore()
        pmap = ProtocolMapper(index, target, evidence).build()
        builder = ModelBuilder(index, pmap, target, evidence)
        cls.model = builder.build()
        cls.notes = builder.notes.notes

    def test_epoch_domain_is_the_counter_window(self):
        self.assertEqual(self.model.variables["epoch"],
                         {"type": "int", "initial": 0,
                          "domain": list(range(0, 9))})

    def test_note_discloses_evidence(self):
        self.assertTrue(
            any("epoch: int domain [0..8] derived from code evidence" in n
                for n in self.notes), f"notes: {self.notes}")


def _sat_model() -> Model:
    m = Model(
        version=0, initial_state="START",
        variables={"mode": {"type": "string", "initial": "A",
                            "domain": ["A", "B"]}},
        input_fields={"ctype": {"domain": [20, 21, 22], "events": []}},
    )
    m.transitions.append(
        Transition(source_state="*", input_event="Alert", trace_id="t-carrier-a",
                   guard={"var": "mode", "op": "==", "value": "A"},
                   target_state="*"))
    m.transitions.append(
        Transition(source_state="*", input_event="Handshake", trace_id="t-other",
                   guard=None, target_state="*"))
    m.version_hash = m.snapshot_hash()
    return m


class TestApplyGuardSatAndLiveness(unittest.TestCase):
    def test_contradictory_guard_marks_dead_and_event(self):
        refiner = Refiner(_sat_model())
        refiner.apply_guard("Alert", {"var": "mode", "op": "==", "value": "B"},
                            "RFC 5246 6.2.1", "test: contradiction")
        entry = refiner.changelog[-1]
        self.assertEqual(entry["sat_checked"], 1)
        self.assertEqual(len(entry["dead_transitions"]), 1)
        self.assertEqual(entry["dead_event"], "Alert")
        dead = [t for t in refiner.current.transitions
                if t.input_event == "Alert"][0]
        self.assertEqual(dead.validation_status, "dead-guard")

    def test_satisfiable_guard_stays_live(self):
        refiner = Refiner(_sat_model())
        refiner.apply_guard("Alert", {"var": "mode", "op": "==", "value": "A"},
                            "RFC 5246 6.2.1", "test: consistent")
        entry = refiner.changelog[-1]
        self.assertEqual(entry["dead_transitions"], [])
        self.assertNotIn("dead_event", entry)

    def test_mixed_carriers_only_the_contradiction_dies(self):
        m = _sat_model()
        m.transitions.append(
            Transition(source_state="*", input_event="Alert", trace_id="t-carrier-b",
                       guard=None, target_state="*"))
        refiner = Refiner(m)
        refiner.apply_guard("Alert", {"var": "mode", "op": "==", "value": "B"},
                            "RFC 5246 6.2.1", "test: mixed")
        entry = refiner.changelog[-1]
        self.assertEqual(len(entry["dead_transitions"]), 1)
        self.assertNotIn("dead_event", entry)  # the guardless carrier survives
        statuses = {t.trace_id: t.validation_status
                    for t in refiner.current.transitions
                    if t.input_event == "Alert"}
        self.assertIn("unvalidated", statuses.values())
        self.assertIn("dead-guard", statuses.values())

    def test_dead_mark_is_hash_excluded(self):
        # the load-bearing property for pin stability: flipping
        # validation_status (incl. the dead-guard mark set BEFORE the hash
        # was computed in apply_guard) cannot move snapshot_hash
        refiner = Refiner(_sat_model())
        refiner.apply_guard("Alert", {"var": "mode", "op": "==", "value": "B"},
                            "RFC 5246 6.2.1", "test: hash")
        h = refiner.current.version_hash
        for t in refiner.current.transitions:
            t.validation_status = "verified"
        self.assertEqual(refiner.current.snapshot_hash(), h)

    def test_pipeline_marking_keeps_dead_mark(self):
        refiner = Refiner(_sat_model())
        refiner.apply_guard("Alert", {"var": "mode", "op": "==", "value": "B"},
                            "RFC 5246 6.2.1", "test: marking")
        last = refiner.changelog[-1]
        dead_event = _mark_applied_guard(refiner, last, violated=True)
        self.assertEqual(dead_event, "Alert")
        dead_tids = set(last["dead_transitions"])
        alert = [t for t in refiner.current.transitions
                 if t.input_event == "Alert"][0]
        self.assertEqual(alert.validation_status, "dead-guard")
        # and no mark_status churn was recorded for the dead tid
        self.assertFalse(any(
            e.get("action") == "mark_status" and e.get("trace_id") in dead_tids
            for e in refiner.changelog))

    def test_pipeline_marking_live_transition_gets_replay_verdict(self):
        refiner = Refiner(_sat_model())
        refiner.apply_guard("Handshake", {"var": "mode", "op": "==", "value": "B"},
                            "RFC 5246 6.2.1", "test: verdict")
        last = refiner.changelog[-1]
        dead_event = _mark_applied_guard(refiner, last, violated=True)
        self.assertIsNone(dead_event)
        live = [t for t in refiner.current.transitions
                if t.input_event == "Handshake"][0]
        self.assertEqual(live.validation_status, "violated_in_impl")

    def test_marking_noop_for_non_guard_entries(self):
        refiner = Refiner(_sat_model())
        self.assertIsNone(_mark_applied_guard(refiner, {"action": "add_transition"}, False))
        self.assertIsNone(_mark_applied_guard(refiner, {}, False))


if __name__ == "__main__":
    unittest.main()
