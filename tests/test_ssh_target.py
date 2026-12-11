"""Vertical-slice tests for the second demo target (toy SSH transport).

The point of this target: the same machinery - mapping, triage vocabulary,
refinement, probes, audit escalation - runs unchanged on a different protocol
with a different emitter vocabulary, and the per-target RFC excerpt file is
the one the auditor sees (doc 9: second target for the experiment matrix).
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from refinefsm.pipeline import Pipeline  # noqa: E402

# canonical model identity for the demo SSH target (deterministic backend),
# same role as the toytls hash in test_pipeline: environment-independent
# (canonical config-relative paths), so any change here is a model change.
# Re-pinned by backlog 3.3 (ee5ade0c… → 9c99fe11…): kex_attempts' synthetic
# placeholder domain [-1,0,1,2,3,1000] became the code-derived counter
# window [0..8]; transitions are field-identical.
SSH_MODEL_HASH = "9c99fe1161d93693c168e26f1eab2aef"


class TestSSHTarget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out_root = tempfile.mkdtemp(prefix="refinefsm-ssh-")
        cls.res = Pipeline(
            os.path.join(PROJECT, "configs", "target-ssh.yaml"),
            os.path.join(PROJECT, "configs", "properties-ssh.yaml"),
            cls.out_root, run_id="test_ssh",
        ).run()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out_root, ignore_errors=True)

    def test_demo_contract(self):
        res = self.res
        self.assertEqual([d["property_id"] for d in res.defects],
                         ["no-chandata-before-auth", "no-kex-after-disconnect",
                          "invalid-packet-rejected"])
        self.assertEqual(res.unresolved, [])
        self.assertEqual(res.stats["triage"],
                         {"persistent-data": 2, "local-return": 3})
        self.assertEqual(res.stats["audit_findings"], 3)
        self.assertEqual(res.stats["audit_compliant"], 2)
        self.assertEqual(res.stats["audit_violation"], 1)

    def test_escalation_used_the_per_target_rfc_excerpts(self):
        # the violation finding must cite the SSH clause; with the toytls
        # fallback excerpts loaded instead, this audit would have come back
        # unresolved ("no RFC excerpt in context") and never escalated
        violations = [f for f in self.res.audit_findings
                      if f.compliance_judgment == "violation"]
        self.assertEqual(len(violations), 1)
        self.assertIn("RFC 4253", violations[0].rfc_clause)
        escalated = [t for t in self.res.final_model.transitions
                     if t.input_event == "InvalidPacket"
                     and "data_delivered" in t.output_events]
        self.assertTrue(escalated, "over-limit probe must escalate to the model")

    def test_refine_path_added_the_spec_guards(self):
        guards = {t.input_event: str(t.guard) for t in self.res.final_model.transitions}
        self.assertIn("authenticated", guards.get("ChannelData", ""))
        self.assertIn("disconnected", guards.get("KexInit", ""))

    def test_model_identity_is_canonical_and_stable(self):
        self.assertEqual(self.res.final_model.version_hash, SSH_MODEL_HASH)
        locs = [l for t in self.res.final_model.transitions
                for l in t.source_locations]
        files = {getattr(l, "file", str(l)) for l in locs}
        for f in files:
            self.assertTrue(
                str(f).startswith("../targets/demo_ssh/"),
                f"identity paths must be config-relative: {f}")

    def test_llm_config_copy_resolves_ssh_excerpts(self):
        # the glm-5.1 config copy (demo-ssh-llm) must load the SSH target's
        # excerpts, not the generic TLS fallback - the escalation audit would
        # come back unresolved with the wrong protocol's clauses
        pipe = Pipeline(
            os.path.join(PROJECT, "configs", "target-ssh-llm.yaml"),
            os.path.join(PROJECT, "configs", "properties-ssh.yaml"),
            tempfile.mkdtemp(prefix="refinefsm-ssh-llm-cfg-"),
            run_id="test_ssh_llm_cfg",
        )
        excerpts = pipe._load_rfc_excerpts()
        self.assertIn("RFC 4253 section 6.1", excerpts)
        self.assertEqual(excerpts["RFC 4253 section 6.1"]["limits"]["length"], 32768)
        self.assertNotIn("RFC 8446 section 5.1", excerpts)  # TLS fallback absent

    def test_build_notes_disclose_unmapped_outputs(self):
        # the fall-through ignore output never occurs in the initial model
        # (no carrier branch lifts it); the build note surfaces that instead
        # of silently dropping a declared output
        with open(os.path.join(self.res.run_dir, "build_notes.json"),
                  encoding="utf-8") as fh:
            notes = json.load(fh)["notes"]
        unmapped = [n for n in notes if "outputs without model occurrence" in str(n)]
        self.assertTrue(unmapped, f"expected honesty note, got: {notes}")
        self.assertIn("ignored", unmapped[0])

    def test_smv_export_for_the_ssh_model(self):
        smv = os.path.join(self.res.run_dir, "nuxmv", "model.smv")
        self.assertTrue(os.path.isfile(smv))
        with open(smv, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("MODULE main", text)
        self.assertIn("input_event", text)


if __name__ == "__main__":
    unittest.main()
