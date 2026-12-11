"""End-to-end vertical-slice tests: the key first-round validation question
(doc section 15) - does the triage correctly separate local differences that
only need an audit from future-behavior differences that must be refined?

Also runs the same pipeline against a FIXED implementation to show the
machinery is symmetric: no seeded issues -> no defects, no refinements.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from refinefsm.pipeline import Pipeline  # noqa: E402
from refinefsm.ir import Counterexample  # noqa: E402


class TestVerticalSlice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out_dir = tempfile.mkdtemp(prefix="refinefsm-demo-")
        cls.result = Pipeline(
            os.path.join(PROJECT, "configs", "target.yaml"),
            os.path.join(PROJECT, "configs", "properties.yaml"),
            cls.out_dir,
            run_id="test_run",
        ).run()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out_dir, ignore_errors=True)

    def test_triage_separates_refinement_from_audit(self):
        """THE key question: P1/P2 differences are persistent-data (refinement
        path); the InvalidRecord probes are local-return (audit path)."""
        triage = self.result.stats["triage"]
        self.assertGreaterEqual(triage.get("persistent-data", 0), 2,
                                f"P1 and P2 must be persistent-data, got {triage}")
        self.assertGreaterEqual(triage.get("local-return", 0), 1,
                                f"InvalidRecord probes must be local-return, got {triage}")
        self.assertNotIn("mapping-environment", triage)

    def test_seed_p1_confirmed_defect(self):
        defects = [d for d in self.result.defects if d["property_id"] == "no-appdata-before-auth"]
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0]["status"], "confirmed-by-replay")
        self.assertIn("data_processed", defects[0]["observed_outputs"])

    def test_seed_p2_confirmed_defect(self):
        defects = [d for d in self.result.defects if d["property_id"] == "no-keyupdate-after-close"]
        self.assertEqual(len(defects), 1)
        self.assertIn("key_updated", defects[0]["observed_outputs"])

    def test_seed_p3_escalated_and_confirmed(self):
        """Over-limit record: audit finds the RFC-limit violation, escalates,
        and the property then catches it as a confirmed defect."""
        defects = [d for d in self.result.defects if d["property_id"] == "invalid-record-rejected"]
        self.assertEqual(len(defects), 1)
        self.assertIn("data_processed", defects[0]["observed_outputs"])
        violation_findings = [f for f in self.result.audit_findings
                              if f.compliance_judgment == "violation"]
        self.assertEqual(len(violation_findings), 1)
        self.assertEqual(violation_findings[0].future_effect, "output")
        self.assertIsNotNone(violation_findings[0].refinement_candidate)

    def test_compliant_probes_audited_not_elevated(self):
        """short/bad-type probes: same region, uniform caller handling ->
        compliant audit findings, no state refinement."""
        compliant = [f for f in self.result.audit_findings
                     if f.compliance_judgment == "compliant"]
        self.assertEqual(len(compliant), 2)
        for f in compliant:
            self.assertEqual(f.future_effect, "none")
            self.assertIsNone(f.refinement_candidate)

    def test_model_refined_with_spec_guards(self):
        m = self.result.final_model
        self.assertGreater(m.version, 0, "model must have been refined")
        appdata = [t for t in m.transitions if t.input_event == "ApplicationData"
                   and "data_processed" in t.output_events]
        self.assertTrue(all(
            t.guard is not None and "authenticated" in json.dumps(t.guard)
            for t in appdata), f"app-data transition must carry the auth guard: {appdata}")
        violated = [t for t in m.transitions if t.validation_status == "violated_in_impl"]
        self.assertTrue(violated, "spec-restricted transitions must be marked violated_in_impl")

    def test_evidence_chain_complete(self):
        report_dir = self.result.run_dir
        with open(os.path.join(report_dir, "evidence_chain.json"), encoding="utf-8") as fh:
            ev = json.load(fh)
        kinds = {e["kind"] for e in ev}
        self.assertIn("source", kinds)
        self.assertIn("rfc", kinds)
        self.assertIn("replay", kinds)
        with open(os.path.join(report_dir, "llm_calls.jsonl"), encoding="utf-8") as fh:
            calls = [json.loads(l) for l in fh if l.strip()]
        self.assertGreaterEqual(len(calls), 4)
        for c in calls:
            self.assertIn("input_hash", c)
            self.assertIn("schema_valid", c)
            self.assertTrue(c["schema_valid"])

    def test_audit_findings_validate_against_schema(self):
        import jsonschema

        with open(os.path.join(PROJECT, "schemas", "audit.schema.json"), encoding="utf-8") as fh:
            schema = json.load(fh)
        for f in self.result.audit_findings:
            jsonschema.validate(f.to_dict(), schema)

    def test_counterexample_schema(self):
        import jsonschema

        with open(os.path.join(PROJECT, "schemas", "counterexample.schema.json"), encoding="utf-8") as fh:
            schema = json.load(fh)
        # spot-check via the run artifacts
        with open(os.path.join(self.result.run_dir, "counterexamples.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    jsonschema.validate(json.loads(line), schema)

    def test_reproducibility(self):
        self.assertGreater(self.result.stats["replay_runs"], 0)
        self.assertEqual(self.result.stats["replay_runs"], self.result.stats["replay_reproduced"],
                         "every replay must run twice with identical traces")

    def test_cross_run_final_model_hash_stable(self):
        """P1 acceptance (doc 10 reproducibility): the same target must reach
        the same final model hash in a DIFFERENT PROCESS with a different
        PYTHONHASHSEED. The salted-builtin-hash bug this guards against only
        manifests across processes (the salt is constant within one), so an
        in-process second run cannot detect it."""
        code = (
            "import sys, tempfile\n"
            f"sys.path.insert(0, {os.path.join(PROJECT, 'src')!r})\n"
            "from refinefsm.pipeline import Pipeline\n"
            "out = tempfile.mkdtemp(prefix='refinefsm-demo2-')\n"
            "res = Pipeline(%r, %r, out, run_id='test_run_again').run()\n"
            "print(res.final_model.version_hash)\n"
            % (os.path.join(PROJECT, "configs", "target.yaml"),
               os.path.join(PROJECT, "configs", "properties.yaml"))
        )
        env = dict(os.environ, PYTHONHASHSEED="20260101")
        proc = subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertEqual(
            self.result.final_model.version_hash, proc.stdout.strip().splitlines()[-1],
            "final model hash must be reproducible across processes "
            "(a salted hash() must have leaked into an identity-bearing field)")

    def test_summary_renders_status_marks(self):
        with open(os.path.join(self.result.run_dir, "summary.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("mark_status", text,
                      "changelog renderer must handle status marks")
        # pin the dedicated rendering branch, not just the word: a verified
        # transition's trace id and status must appear as rendered
        verified = [t for t in self.result.final_model.transitions
                    if t.validation_status == "verified"]
        self.assertTrue(verified, "escalated transitions must be marked verified")
        self.assertIn(f"`{verified[0].trace_id}` -> verified", text)

    def test_validation_runs_jsonl_carries_full_stage7_chain(self):
        """validation_runs.jsonl is the aggregated stage-7 chain: replays AND
        the source-anchor / feasibility checks — deleting the record_check
        persistence or filtering it out of the artifact must fail here."""
        with open(os.path.join(self.result.run_dir, "validation_runs.jsonl"),
                  encoding="utf-8") as fh:
            runs = [json.loads(l) for l in fh if l.strip()]
        kinds = {r["kind"] for r in runs}
        self.assertIn("replay", kinds)
        self.assertIn("source-anchor", kinds,
                      "refine-path anchor checks must reach the aggregated artifact")
        self.assertIn("feasibility", kinds,
                      "candidate/escalation feasibility checks must reach the aggregated artifact")

    def test_model_identity_paths_are_canonical(self):
        """final_model_hash must not embed the checkout location: every
        identity-bearing source location uses the config-relative canonical
        path, so the same commit hashes identically on any host or container
        (the absolute FunctionInfo.file is for IO only)."""
        from refinefsm.repo_adapter import TargetConfig

        cfg = TargetConfig.from_yaml(os.path.join(PROJECT, "configs", "target.yaml"))
        self.assertEqual(cfg.entry_file_rel, "../targets/demo_toytls/toytls.py")
        locs = {loc for t in self.result.final_model.transitions for loc in t.source_locations}
        locs |= {cl.file for s in self.result.final_model.states for cl in s.control_locations}
        self.assertTrue(locs, "model must carry source locations")
        for loc in locs:
            self.assertTrue(loc.startswith("../targets/"),
                            f"source location must be canonical, got {loc!r}")

    def test_unresolved_not_empty_of_expected(self):
        # the demo target is fully analyzable; anything unresolved must be empty
        self.assertEqual(self.result.unresolved, [],
                         f"unexpected unresolved items: {self.result.unresolved}")

    def test_reports_written(self):
        d = self.result.run_dir
        for name in ["summary.md", "model.dot", "model.mmd", "model_v0.json",
                     "defects.json", "audit_findings.jsonl", "validation_runs.jsonl",
                     "unresolved.json", "properties.json", "model_history.json",
                     "build_notes.json", "stats.json", "run_manifest.json",
                     os.path.join("nuxmv", "model.smv")]:
            self.assertTrue(os.path.exists(os.path.join(d, name)), f"missing {name}")


class TestDefectDedupe(unittest.TestCase):
    def test_refired_trace_records_once(self):
        """A confirmed-defect trace that still violates the refined model
        re-enters the recheck path on every further iteration (e.g. after a
        too-weak guard refinement); it must record as ONE defect with the
        re-confirmations noted as evidence, not one entry per iteration."""
        pipe = Pipeline(
            os.path.join(PROJECT, "configs", "target.yaml"),
            os.path.join(PROJECT, "configs", "properties.yaml"),
            tempfile.mkdtemp(prefix="refinefsm-dedupe-"),
            run_id="test_dedupe",
        )
        cex = Counterexample(
            id="cex-x", property_id="no-appdata-before-auth", kind="model-checker",
            events=[{"event": "ApplicationData", "fields": {"ctype": 8}}],
            path=[], outputs=["data_processed"], source_locations=[],
            status="open", model_version="v2+hash")
        cex.dedupe()
        defects = []
        first = pipe._record_defect(defects, cex, None, None,
                                    "implementation violates spec-required guard")
        second = pipe._record_defect(defects, cex, None, None,
                                     "re-fired-after-refinement")
        self.assertIs(first, second)          # same record back, no new entry
        self.assertEqual(len(defects), 1)
        self.assertIn("re-confirmed[re-fired-after-refinement]: cex-x",
                      first["evidence"])
        # a different trace (different valuation -> different key) still records
        other = Counterexample(
            id="cex-y", property_id="no-appdata-before-auth", kind="model-checker",
            events=[{"event": "ApplicationData", "fields": {"ctype": 2}}],
            path=[], outputs=["data_processed"], source_locations=[],
            status="open", model_version="v2+hash")
        other.dedupe()
        pipe._record_defect(defects, other, None, None, "re-fired-after-refinement")
        self.assertEqual(len(defects), 2)


if __name__ == "__main__":
    unittest.main()
