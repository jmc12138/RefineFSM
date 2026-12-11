"""Campaign orchestration test: artifacts, status, determinism."""

import json
import os
import sys
import tempfile
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "targets", "demo_toyfields"))

import toyfields  # noqa: E402
from refinefsm.paper.campaign import CampaignConfig, run_target  # noqa
from refinefsm.paper.compliance import (FieldRule,  # noqa: E402
                                        RulePack)

PACK = RulePack(protocol="toyfields", field_rules=(
    FieldRule(id="rectype", protocol="toyfields",
              field="record_type", legal=((20, 24),),
              required_alert="alert",
              clause={"document": "RFC 8446", "section": "5"}),
    FieldRule(id="sigalg", protocol="toyfields",
              field="sig_alg", legal=((4, 4),),
              required_alert="alert",
              clause={"document": "RFC 8446", "section": "4.4.2"}),
))


def config(out):
    return CampaignConfig(
        target="toyfields", protocol="toyfields", role="server",
        out_dir=out, rules=PACK, max_runs=500000,
        conformance_depth=2, conformance_max_words=5000,
        partition_max_probes=256, solve_all_fields=True,
        n_random=1, n_multi=1)


class TestCampaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="paper-campaign-")
        cls.out = os.path.join(cls.tmp, "cell")
        cls.target = toyfields.ToyFieldsTarget()
        cls.result = run_target(cls.target, config(cls.out))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def read(self, *parts):
        with open(os.path.join(self.out, *parts), encoding="utf-8") as fh:
            return fh.read()

    def test_status_and_counts(self):
        self.assertEqual(self.result.status, "complete")
        self.assertGreater(len(self.result.alphabet.symbols), 0)
        self.assertGreater(len(self.result.alphabet.b_records), 0)
        self.assertGreater(len(self.result.findings), 0)

    def test_artifact_tree(self):
        for rel in ("versions.json", "RESULTS.md", "SHA256SUMS",
                    "alphabet/alphabet.json",
                    "alphabet/b_records.jsonl",
                    "learn/machine.json",
                    "learn/conformance.json",
                    "comply/findings.json",
                    "statevars/funnel.json"):
            self.assertTrue(os.path.exists(os.path.join(self.out, rel)),
                            rel)

    def test_machine_is_paper_mode(self):
        machine = json.loads(self.read("learn", "machine.json"))
        self.assertEqual(machine["state_identity"], "paper")
        self.assertEqual(len(machine["states"]), 5)
        self.assertTrue(machine["edges"])

    def test_findings_are_set_scoped(self):
        findings = json.loads(self.read("comply", "findings.json"))
        vs = [f for f in findings if f["verdict"] == "violation"]
        self.assertTrue(vs)
        for f in vs:
            self.assertTrue(f["illegal_scope"])
            self.assertIsNotNone(f["clause"] if "clause" in f else None)
        self.assertTrue(any(f["rule_id"] == "rectype" for f in vs))

    def test_checksums_cover_cell(self):
        lines = self.read("SHA256SUMS").strip().splitlines()
        self.assertGreaterEqual(len(lines), 8)
        for line in lines:
            digest, rel = line.split("  ", 1)
            self.assertEqual(len(digest), 64)
            self.assertTrue(os.path.exists(os.path.join(self.out, rel)))

    def test_versions_record_learner_hash(self):
        version = json.loads(self.read("versions.json"))
        self.assertEqual(len(version["learner_sha256"]), 64)
        self.assertEqual(version["status"], "complete")
        self.assertEqual(version["restore_modes"]["q1"], "snapshot")

    def test_deterministic_across_runs(self):
        out2 = os.path.join(self.tmp, "cell2")
        run_target(toyfields.ToyFieldsTarget(), config(out2))
        for rel in ("learn/machine.json", "comply/findings.json",
                    "alphabet/alphabet.json"):
            with open(os.path.join(self.out, rel), encoding="utf-8") as fh:
                a = fh.read()
            with open(os.path.join(out2, rel), encoding="utf-8") as fh:
                b = fh.read()
            self.assertEqual(a, b, rel)


if __name__ == "__main__":
    unittest.main()
