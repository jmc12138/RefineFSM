"""Reject-class matching on compliant shortcuts (backlog 3.4).

The audit's closed-world shortcut read "record not accepted ⇒ compliant"
without ever checking the RFC-mandated ERROR CLASS of the rejection —
tlslite-ng #469 is exactly the miss class (an undefined record content type
surfaces as ``record_overflow`` instead of the generic bad-record
rejection). The excerpt now carries machine-readable ``reject_class``
(same field keys as ``limits``, values = the mandated class in the target's
OUTPUT vocabulary); a rejected probe observed in a DIFFERENT class is a
violation with an add_transition candidate carrying the observed (wrong)
outputs, so the model represents the wrong-class branch and the property
layer can catch it. Rejections in the mandated class, excerpts without
reject_class, and class-invisible rejections keep the closed-world
compliant shortcut byte-for-byte — which is why adding the keys to the two
tlslite excerpts is expected to be hash-neutral for all four pinned targets
(none of their current rejections is wrong-class).
"""

import os
import sys
import unittest

import yaml

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from refinefsm.llm_auditor import (  # noqa: E402
    AuditContext,
    DeterministicBackend,
    LLMCallLog,
    LLMAuditor,
    _PROMPTS,
)

EXCERPT = {
    "clause": "RFC 5246 section 6.2.1",
    "text": "Records whose header cannot be mapped to a defined record MUST "
            "be rejected without further processing.",
    "limits": {"content_types": [20, 21, 22, 23], "length": {"max": 18432}},
    "reject_class": {"content_types": "malformed_rejected",
                     "length": "overflow_rejected"},
}

SLICE = {"file": "harness.py", "function": "handle_record",
         "line_start": 10, "line_end": 20, "text": "if ctype == 22: ..."}


def _probe(**over):
    probe = {
        "input_field": "content_types",
        "value": 99,
        "accepted": False,
        "observed_outputs": ["malformed_rejected"],
        "event": "RawRecord",
    }
    probe.update(over)
    return probe


def _payload(probe, excerpt=None):
    return {
        # audit.schema.json pins source_location to file:function:LINE (no
        # line ranges)
        "source_location": "harness.py:handle_record:10",
        "condition": "ctype == 99",
        "observed_result": "rejected",
        "caller_handling": "uniform",
        "source_slice": SLICE,
        "rfc_excerpt": excerpt if excerpt is not None else dict(EXCERPT),
        "boundary_probe": probe,
    }


class TestRejectClassJudgment(unittest.TestCase):
    def setUp(self):
        self.backend = DeterministicBackend()

    def test_mandated_class_rejection_stays_compliant(self):
        out = self.backend.complete_json(
            "audit_local_difference", _payload(_probe()))
        self.assertEqual(out["compliance_judgment"], "compliant")
        # byte-stable with the pre-3.4 compliant record: no extra evidence
        self.assertEqual(out["evidence"], [
            f"source:{SLICE['file']}:{SLICE['function']}:"
            f"{SLICE['line_start']}-{SLICE['line_end']}",
            f"rfc:{EXCERPT['clause']}",
        ])

    def test_wrong_class_rejection_is_a_violation(self):
        # #469 shape: rejected, but in the overflow class instead of the
        # mandated generic bad-record class
        out = self.backend.complete_json("audit_local_difference", _payload(
            _probe(observed_outputs=["overflow_rejected"])))
        self.assertEqual(out["compliance_judgment"], "violation")
        self.assertEqual(out["future_effect"], "output")
        self.assertTrue(any("RFC-mandated class: malformed_rejected" in e
                            for e in out["evidence"]), out["evidence"])
        cand = out["refinement_candidate"]
        self.assertEqual(cand["kind"], "add_transition")
        self.assertEqual(cand["output_events"], ["overflow_rejected"])
        self.assertEqual(cand["guard"],
                         {"field": "content_types", "op": "==", "value": 99})

    def test_wrong_class_full_valuation_guard_when_multi_field(self):
        out = self.backend.complete_json("audit_local_difference", _payload(
            _probe(observed_outputs=["overflow_rejected"],
                   fields={"ctype": 99, "flen": 5})))
        self.assertEqual(out["refinement_candidate"]["guard"], {
            "and": [{"field": "ctype", "op": "==", "value": 99},
                    {"field": "flen", "op": "==", "value": 5}]})

    def test_no_reject_class_keeps_closed_world_shortcut(self):
        excerpt = {k: v for k, v in EXCERPT.items() if k != "reject_class"}
        out = self.backend.complete_json(
            "audit_local_difference",
            _payload(_probe(observed_outputs=["overflow_rejected"]), excerpt))
        self.assertEqual(out["compliance_judgment"], "compliant")

    def test_class_invisible_rejection_falls_back_to_compliant(self):
        # observed_outputs empty: the class cannot be checked, and claiming a
        # violation without seeing the class would be fabrication
        out = self.backend.complete_json(
            "audit_local_difference", _payload(_probe(observed_outputs=[])))
        self.assertEqual(out["compliance_judgment"], "compliant")

    def test_field_without_its_own_reject_class_untouched(self):
        # rejected length probe, but the excerpt declares no class for it
        excerpt = {"clause": EXCERPT["clause"], "text": EXCERPT["text"],
                   "limits": EXCERPT["limits"],
                   "reject_class": {"content_types": "malformed_rejected"}}
        out = self.backend.complete_json("audit_local_difference", _payload(
            _probe(input_field="length", value=20000,
                   observed_outputs=["overflow_rejected"]), excerpt))
        self.assertEqual(out["compliance_judgment"], "compliant")


class TestRejectClassThroughTheAuditor(unittest.TestCase):
    """The wrong-class record must survive the real interface: schema
    validation, evidence citation checking, call logging."""

    def setUp(self):
        self.schemas = os.path.join(PROJECT, "schemas")
        self.auditor = LLMAuditor(DeterministicBackend(), self.schemas,
                                  LLMCallLog(None))

    def _ctx(self, probe):
        p = _payload(probe)
        return AuditContext(
            question="is the rejection in the mandated class?",
            source_location=p["source_location"],
            condition=p["condition"],
            observed_result=p["observed_result"],
            caller_handling=p["caller_handling"],
            source_slice=p["source_slice"],
            rfc_excerpt=p["rfc_excerpt"],
            boundary_probe=p["boundary_probe"],
        )

    def test_wrong_class_finding_validates_and_carries_candidate(self):
        finding = self.auditor.audit_local_difference(self._ctx(
            _probe(observed_outputs=["overflow_rejected"])))
        self.assertEqual(finding.compliance_judgment, "violation")
        self.assertEqual(finding.future_effect, "output")
        self.assertEqual(finding.rfc_clause, EXCERPT["clause"])
        self.assertEqual(finding.refinement_candidate["kind"],
                         "add_transition")

    def test_mandated_class_finding_is_compliant(self):
        finding = self.auditor.audit_local_difference(self._ctx(_probe()))
        self.assertEqual(finding.compliance_judgment, "compliant")
        self.assertIsNone(finding.refinement_candidate)


class TestRejectClassConfigAndPrompt(unittest.TestCase):
    def test_prompt_states_the_reject_class_exception(self):
        # pure append after the pinned closed-world sentences (assertIn pins
        # stay green; the exception must be stated so both backends share
        # judgment semantics)
        prompt = _PROMPTS["audit_local_difference"]
        self.assertIn("reject_class", prompt)
        self.assertIn("WRONG class", prompt)
        self.assertIn("rejection never contradicts", prompt)  # pin intact

    def test_shipped_excerpts_reject_class_keys_are_limit_keys(self):
        # the 1.2 lesson (forbid_outputs typo ⇒ silently inert), applied to
        # the new field: a reject_class key that matches no limits key would
        # never fire
        for name in ("rfc_excerpts_tlslite-ng.yaml",
                     "rfc_excerpts_tlslite-defrag.yaml"):
            with open(os.path.join(PROJECT, "configs", name),
                      encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
            for clause, entry in data.items():
                rc = entry.get("reject_class") or {}
                self.assertTrue(rc, f"{name}:{clause} must carry reject_class")
                self.assertLessEqual(set(rc), set(entry.get("limits") or {}),
                                     f"{name}:{clause} reject_class keys "
                                     f"must be limits keys")
                for field, cls in rc.items():
                    self.assertIsInstance(cls, str) and self.assertTrue(cls)

    def test_demo_excerpts_untouched(self):
        # the demo targets' excerpts carry no reject_class: their rejections
        # have no RFC-named class in the demo vocabulary, and keeping them
        # untouched is what holds the freshly re-pinned demo hashes
        for name in ("rfc_excerpts.yaml", "rfc_excerpts_demo-ssh.yaml"):
            path = os.path.join(PROJECT, "configs", name)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            for clause, entry in data.items():
                self.assertNotIn("reject_class", entry or {},
                                 f"{name}:{clause} must stay reject_class-free")

    def test_alert_excerpt_reject_class_deliberately_absent(self):
        # target #5 (one layer up) expresses the wrong-class deviation
        # DIRECTLY in the property's forbid_outputs - at that boundary the
        # rejection class is a first-class observable output, so the 3.4
        # reject_class excerpt machinery is not just unneeded, a mapping
        # would MISFIRE (the heartbeat-delivery probe is not accepted under
        # the class property, so content_types -> unexpected_message_alert
        # would flag the delivery as a wrong-class rejection; a length
        # mapping plus the forbidden record_overflow_alert would false-flag
        # the RFC-correct overlong rejection). Pin the absence so a future
        # edit cannot reintroduce the misfire silently.
        path = os.path.join(PROJECT, "configs", "rfc_excerpts_tlslite-alert.yaml")
        if not os.path.exists(path):
            self.skipTest("alert excerpt not present")
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        for clause, entry in data.items():
            self.assertNotIn("reject_class", entry or {},
                             f"rfc_excerpts_tlslite-alert.yaml:{clause} "
                             f"must stay reject_class-free (class property)")
            limits = entry.get("limits") or {}
            self.assertIn("content_types", limits)
            self.assertNotIn("length", limits,
                             "a length limit plus the forbidden "
                             "record_overflow_alert would false-flag the "
                             "correct overlong rejection")

    def test_msgsock_excerpt_reject_class_deliberately_absent(self):
        # target #6 (MessageSocket boundary) rejects undefined content
        # types with the record layer's RAW exception classes, and the
        # #469 wrong-class root cause is already ledgered at the class
        # (target #3) and alert (target #5) boundaries - this property
        # speaks about version acceptance only. A reject_class mapping
        # here would also misfire on the CLEAN-ABRUPT true negatives
        # (truncated header / header-only records close without any
        # rejection class). Pin the absence so a future edit cannot
        # reintroduce the misfire silently.
        path = os.path.join(PROJECT, "configs",
                            "rfc_excerpts_tlslite-msgsock.yaml")
        if not os.path.exists(path):
            self.skipTest("msgsock excerpt not present")
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        for clause, entry in data.items():
            self.assertNotIn("reject_class", entry or {},
                             f"rfc_excerpts_tlslite-msgsock.yaml:{clause} "
                             f"must stay reject_class-free (version "
                             f"acceptance property; #469 owned upstream)")
            limits = entry.get("limits") or {}
            self.assertIn("version_major", limits)


if __name__ == "__main__":
    unittest.main()
