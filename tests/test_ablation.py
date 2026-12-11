"""Ablation matrix tests (doc 9.4): each stage switch, when disabled, removes
exactly that stage's contribution - and never fakes convergence or unresolved
failures. The reduced outcome IS the ablation signal.

Variant configs are written INTO configs/ (entry paths resolve relative to the
config's directory) and removed after the run.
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

_OUT_ROOT = tempfile.mkdtemp(prefix="refinefsm-abl-")
_RESULTS = {}


def _run_variant(name, ablation=None):
    """Run one variant once (cached); deterministic backend, demo target."""
    if name in _RESULTS:
        return _RESULTS[name]
    base = open(os.path.join(PROJECT, "configs", "target.yaml"), encoding="utf-8").read()
    cfg_path = os.path.join(PROJECT, "configs", f"_ablation_test_{name}.yaml")
    text = base
    if ablation:
        text += "\nablation:\n" + "".join(
            f"  {k}: {str(v).lower()}\n" for k, v in ablation.items())
    with open(cfg_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    try:
        res = Pipeline(
            cfg_path,
            os.path.join(PROJECT, "configs", "properties.yaml"),
            _OUT_ROOT, run_id=f"abl-{name}",
        ).run()
    finally:
        os.remove(cfg_path)
    _RESULTS[name] = res
    return res


def _cex_statuses(res):
    statuses = {}
    path = os.path.join(res.run_dir, "counterexamples.jsonl")
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            statuses[c.get("status", "?")] = statuses.get(c.get("status", "?"), 0) + 1
    return statuses


def tearDownModule():
    shutil.rmtree(_OUT_ROOT, ignore_errors=True)


class TestAblationMatrix(unittest.TestCase):

    def test_full_system_reaches_demo_contract(self):
        res = _run_variant("full")
        self.assertEqual(len(res.defects), 3)
        self.assertEqual(len(res.audit_findings), 3)
        self.assertEqual(res.unresolved, [])
        self.assertEqual(res.stats["triage"], {"persistent-data": 2, "local-return": 3})
        # no switches recorded: the full system is the default
        self.assertEqual(res.stats["ablation"], {})
        # the refine path guarded the app-data transition with the spec-
        # required authenticated predicate
        guarded = [t for t in res.final_model.transitions
                   if t.input_event == "ApplicationData" and "authenticated" in str(t.guard)]
        self.assertTrue(guarded, "full run must add the auth guard")

    def test_no_refinement_degrades_the_model_not_the_defects(self):
        """Without refinement the same defects are still found (the recheck
        path replays the implementation and confirms them), but no spec-conform
        model is produced: the auth guard is never added."""
        res = _run_variant("no-refinement", {"refinement": False})
        full = _run_variant("full")
        self.assertEqual(len(res.defects), 3)
        self.assertEqual(res.unresolved, [])
        self.assertEqual(res.stats["ablation"], {"refinement": False})
        statuses = _cex_statuses(res)
        self.assertGreaterEqual(statuses.get("skipped-refinement", 0), 2)
        guarded = [t for t in res.final_model.transitions
                   if t.input_event == "ApplicationData" and "authenticated" in str(t.guard)]
        self.assertFalse(guarded, "refinement disabled must not add guards")
        self.assertNotEqual(res.final_model.version_hash, full.final_model.version_hash)

    def test_no_audit_loses_the_local_return_channel(self):
        """All three audit findings come from probes/local-returns; disabling
        audit drops them (and defect-003 with it) without inventing
        unresolved records."""
        res = _run_variant("no-audit", {"audit": False})
        self.assertEqual(len(res.defects), 2)
        self.assertEqual(res.audit_findings, [])
        self.assertEqual(res.unresolved, [])
        self.assertEqual(res.stats["ablation"], {"audit": False})
        statuses = _cex_statuses(res)
        self.assertGreaterEqual(statuses.get("skipped-audit", 0), 3)
        self.assertNotIn("unresolved", statuses)

    def test_no_escalation_records_the_gap_honestly(self):
        """The audit still judges (3 findings, 1 violation) but never escalates
        to the model: defect-003 is lost and the flagged probe is recorded as
        an unresolved probe-not-escalated - surfaced, not faked."""
        res = _run_variant("no-escalation", {"escalation": False})
        self.assertEqual(len(res.defects), 2)
        self.assertEqual(len(res.audit_findings), 3)
        self.assertEqual(res.stats["ablation"], {"escalation": False})
        kinds = [u.get("kind") for u in res.unresolved]
        self.assertIn("probe-not-escalated", kinds)
        # no escalated InvalidRecord transition entered the model
        escalated = [t for t in res.final_model.transitions
                     if t.input_event == "InvalidRecord"
                     and "data_processed" in t.output_events]
        self.assertEqual(escalated, [])

    def test_no_probes_drops_the_boundary_channel(self):
        """Probes are the only source of local-return work here: disabling
        them halves the counterexamples and removes all audit findings."""
        res = _run_variant("no-probes", {"probes": False})
        self.assertEqual(len(res.defects), 2)
        self.assertEqual(res.audit_findings, [])
        self.assertEqual(res.unresolved, [])
        self.assertEqual(res.stats["ablation"], {"probes": False})
        self.assertEqual(res.stats["triage"], {"persistent-data": 2})
        self.assertLess(res.stats["llm_calls"], _run_variant("full").stats["llm_calls"])

    def test_runs_csv_records_every_variant(self):
        import csv
        for name, abl in (
            ("full", None),
            ("no-refinement", {"refinement": False}),
            ("no-audit", {"audit": False}),
            ("no-escalation", {"escalation": False}),
            ("no-probes", {"probes": False}),
        ):
            _run_variant(name, abl)  # cached after the first run
        with open(os.path.join(_OUT_ROOT, "runs.csv"), encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        by_id = {r["run_id"]: r for r in rows}
        for name in by_id:
            self.assertTrue(name.startswith("abl-"), name)
        self.assertIn("abl-no-audit", by_id)
        self.assertEqual(by_id["abl-no-audit"]["confirmed_defects"], "2")
        self.assertEqual(by_id["abl-full"]["confirmed_defects"], "3")


if __name__ == "__main__":
    unittest.main()
