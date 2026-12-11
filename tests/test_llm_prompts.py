"""Regression tests for the OpenAI-compat backend contract (doc 7.3).

The offline deterministic backend never renders templates or opens sockets,
so two defects survived until the first real-endpoint run: an unescaped
brace in a prompt template (KeyError 'status') and a 60 s read timeout that
crashed the whole pipeline on a reasoning model. These tests pin both.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from refinefsm.llm_auditor import (
    _PROMPTS,
    _render_prompt,
    AuditContext,
    BackendError,
    DeterministicBackend,
    LLMAuditor,
    LLMCallLog,
    RefinementContext,
)


class TestPromptRendering(unittest.TestCase):

    def test_all_templates_render_with_payload_only(self):
        for template_id in _PROMPTS:
            prompt = _render_prompt(template_id, {"some": "context"})
            self.assertIn('"some": "context"', prompt)

    def test_propose_refinement_keeps_literal_json_shape(self):
        prompt = _render_prompt("propose_refinement", {"cex": 1})
        self.assertIn("{status: proposed|unresolved", prompt)
        self.assertIn("{kind: add_guard|add_transition", prompt)


class _FailingBackend:
    name = "failing"
    model = "test"
    temperature = 0.0

    def complete_json(self, template_id, payload):
        raise BackendError("boom")


class TestBackendErrorResilience(unittest.TestCase):

    def setUp(self):
        import os
        project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.schemas_dir = os.path.join(project, "schemas")
        self.auditor = LLMAuditor(_FailingBackend(), self.schemas_dir, LLMCallLog(None))

    def _ctx(self):
        return AuditContext(
            question="q",
            source_location="f.py:fn:1",
            condition="len < MIN",
            observed_result="INVALID_LENGTH",
            caller_handling="ignored",
            source_slice={"file": "f.py", "function": "fn", "text": "pass"},
        )

    def test_audit_returns_unresolved_on_backend_error(self):
        finding = self.auditor.audit_local_difference(self._ctx())
        self.assertEqual(finding.compliance_judgment, "unresolved")
        self.assertTrue(any("backend-error" in e for e in finding.evidence))

    def test_propose_returns_unresolved_on_backend_error(self):
        rctx = RefinementContext(
            question="q",
            counterexample={"events": []},
            property_info={"id": "p1", "rfc": "RFC 8446", "require_guard": "x",
                           "statement": "s"},
            model_transitions=[],
            source_slice={"file": "f.py", "function": "fn", "text": "pass"},
        )
        result = self.auditor.propose_refinement(rctx)
        self.assertEqual(result["status"], "unresolved")
        self.assertIn("backend-error", result["reason"])


class TestEvidenceNormalization(unittest.TestCase):
    """Real models cite clauses as list-or-string; Refiner needs one string."""

    def test_list_of_clauses_joins(self):
        from refinefsm.refiner import _norm_evidence
        self.assertEqual(
            _norm_evidence(["RFC 8446 section 4.1", "", "RFC 8446 section 6.1"]),
            "RFC 8446 section 4.1; RFC 8446 section 6.1",
        )

    def test_string_passes_through(self):
        from refinefsm.refiner import _norm_evidence
        self.assertEqual(_norm_evidence("RFC 8446 section 4.1"), "RFC 8446 section 4.1")
        self.assertEqual(_norm_evidence(None), "")


class TestCandidateKindAlias(unittest.TestCase):
    """glm-5.1 emitted kind='guard' for a substantively correct violation
    judgment; without normalization the schema check discarded it and the
    escalation (and defect-003) was missed."""

    def test_alias_normalized(self):
        from refinefsm.llm_auditor import _normalize_candidate_kind
        self.assertEqual(
            _normalize_candidate_kind({"kind": "guard", "event": "InvalidRecord"})["kind"],
            "add_guard",
        )
        self.assertEqual(
            _normalize_candidate_kind({"kind": "transition"})["kind"], "add_transition"
        )
        self.assertEqual(_normalize_candidate_kind({"kind": "add_guard"})["kind"], "add_guard")
        self.assertIsNone(_normalize_candidate_kind(None))

    def test_audit_template_states_kind_enum(self):
        # the prompt must state the same enum the schema enforces (7.3)
        prompt = _PROMPTS["audit_local_difference"]
        for kind in ("add_guard", "add_transition", "add_variable"):
            self.assertIn(kind, prompt)


class TestClosedWorldJudgmentRule(unittest.TestCase):
    """Live glm-5.1 on the generative tlslite target diverged from the
    deterministic backend on exactly the excerpt-silent cases: the dlen=18432
    conforming control (rejected by the real layer - judged violation from
    open-world interop knowledge) and the dlen=0 zero-shape (accepted - judged
    unresolved because no minimum-length clause was loaded). The deterministic
    rule is closed world over the loaded excerpt; the prompt must state that
    rule so both backends apply the same judgment semantics (7.3)."""

    def test_audit_template_states_closed_world_rule(self):
        prompt = _PROMPTS["audit_local_difference"]
        self.assertIn("CLOSED WORLD", prompt)
        # rejection is never a violation of a MUST-reject excerpt
        self.assertIn("rejection never contradicts", prompt)
        # excerpt silence is compliance, not an unresolved (probe branch).
        # These sentences must stay VERBATIM as first phrased: a 2026-10-10
        # rewording (2.2) flipped live glm's reading of accepted-semantics on
        # the converged toytls probe audit and diverged the demo hash; the
        # no-probe branch below is therefore a pure append.
        self.assertIn("excerpt silence about a value is compliance", prompt)
        # unresolved is reserved for materially incomplete context
        self.assertIn("materially", prompt)
        self.assertIn("never", prompt)

    def test_audit_template_states_the_no_probe_branch(self):
        """Backlog 2.2: the audit interface is also used for local-difference
        audits without a boundary probe (triage branch 2), where the excerpt
        TEXT is the judgment basis. The probe-keyed closed-world rule alone
        gives that path no judgment basis; the prompt must carry the second,
        text-based branch with its own silence rule."""
        prompt = _PROMPTS["audit_local_difference"]
        self.assertIn("If boundary_probe is absent", prompt)
        self.assertIn("excerpt TEXT", prompt)
        self.assertIn("explicitly forbids", prompt)
        # text silence on an unprobed difference is unresolved, not compliance
        self.assertIn("leaves the question open", prompt)

    def test_audit_template_states_the_implementation_slice_rule(self):
        """Backlog 2.4: adapter targets attach the vendored implementation's
        own source (implementation_slices) alongside the harness slice. The
        prompt must (a) say what they are, (b) keep the shared citation
        grammar so citing them survives _check_citations, and (c) pin that
        their ABSENCE is not incomplete context - otherwise targets without
        anchors would drift to unresolved. Pure append, like the no-probe
        branch."""
        prompt = _PROMPTS["audit_local_difference"]
        self.assertIn("implementation_slices", prompt)
        self.assertIn("OWN vendored source", prompt)
        self.assertIn("source:file:function:start-end grammar", prompt)
        self.assertIn("never treat their absence as incomplete context", prompt)


class TestDeAnsweredProposer(unittest.TestCase):
    """Backlog 2.3: the property's require_guard IS the fix condition.
    Feeding it verbatim to the proposer made demo convergence
    near-construction-guaranteed (the "proposal" was a readback). The
    LLM-visible payload must not carry it - the live model derives the guard
    from the excerpt + counterexample; the rule backend keeps its structured
    input, and the call log hashes the LLM-visible view."""

    def setUp(self):
        import os
        project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.schemas_dir = os.path.join(project, "schemas")
        self.payload = {
            "question": "q",
            "counterexample": {"events": [{"event": "AppData"}]},
            "property_info": {
                "id": "no-appdata-before-auth",
                "rfc": "RFC 8446 section 4.2",
                "statement": "MUST NOT process application data before auth",
                "require_guard": {"var": "authenticated", "op": "==",
                                  "value": "SENTINEL_ANSWER"},
            },
            "model_transitions": [],
            "source_slice": {"file": "f.py", "function": "fn", "text": "pass"},
            "rfc_excerpt": {"clause": "RFC 8446 section 4.2"},
        }

    def test_visible_payload_strips_the_answer_for_the_proposer(self):
        from refinefsm.llm_auditor import _llm_visible_payload
        visible = _llm_visible_payload("propose_refinement", self.payload)
        self.assertNotIn("require_guard", visible["property_info"])
        self.assertNotIn("SENTINEL_ANSWER", json.dumps(visible, default=str))
        # everything else stays: the model still sees the normative content
        self.assertEqual(visible["property_info"]["statement"],
                         self.payload["property_info"]["statement"])

    def test_other_interfaces_pass_through_verbatim(self):
        from refinefsm.llm_auditor import _llm_visible_payload
        for tid in ("audit_local_difference", "explain_classification"):
            self.assertIs(_llm_visible_payload(tid, self.payload), self.payload)

    def test_openai_prompt_renders_the_de_answered_view(self):
        # what OpenAICompatBackend.complete_json now renders: the guard and
        # its sentinel value never appear in the prompt text
        from refinefsm.llm_auditor import _llm_visible_payload
        prompt = _render_prompt(
            "propose_refinement",
            _llm_visible_payload("propose_refinement", self.payload))
        self.assertNotIn("require_guard", prompt)
        self.assertNotIn("SENTINEL_ANSWER", prompt)
        self.assertIn("RFC 8446 section 4.2", prompt)
        self.assertIn("Derive the guard yourself", prompt)

    def test_rule_backend_still_proposes_the_spec_guard(self):
        # the deterministic backend receives the FULL payload: its contract
        # (and the demo hashes) are unchanged
        backend = DeterministicBackend()
        out = backend.complete_json("propose_refinement", self.payload)
        self.assertEqual(out["status"], "proposed")
        self.assertEqual(out["candidate"]["guard"],
                         self.payload["property_info"]["require_guard"])

    def test_log_hashes_the_llm_visible_view(self):
        from refinefsm.llm_auditor import _llm_visible_payload
        import hashlib
        log = LLMCallLog(None)
        auditor = LLMAuditor(DeterministicBackend(), self.schemas_dir, log)
        ctx = RefinementContext(
            question="q",
            counterexample=self.payload["counterexample"],
            property_info=self.payload["property_info"],
            model_transitions=[],
            source_slice=self.payload["source_slice"],
            rfc_excerpt=self.payload["rfc_excerpt"],
        )
        out = auditor.propose_refinement(ctx)
        self.assertEqual(out["status"], "proposed")
        visible = _llm_visible_payload("propose_refinement", self.payload)
        expect = hashlib.sha256(
            json.dumps(visible, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        self.assertEqual(log.records[-1]["input_hash"], expect)


class TestRefinementSelfRepair(unittest.TestCase):
    """Live glm-5.1 on the ssh target proposed an add_transition with EMPTY
    output_events (an inert transition that changes nothing observable) where
    the spec reading called for add_guard; the proposal was lost as
    unresolved. One validation-feedback re-ask must convert that phrasing
    miss instead (doc 7.3 proposal -> validation -> revision)."""

    def setUp(self):
        import os
        project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.schemas_dir = os.path.join(project, "schemas")

    def _ctx(self):
        return RefinementContext(
            question="q",
            counterexample={"events": [{"event": "KexInit"}]},
            property_info={"id": "p1", "rfc": "RFC 4253 section 11"},
            model_transitions=[],
            source_slice={"file": "f.py", "function": "fn", "text": "pass"},
        )

    def test_inert_candidate_repaired_on_reask(self):
        import io
        answers = [
            {"status": "proposed", "candidate": {  # the live glm-5.1 miss
                "kind": "add_transition", "event": "KexInit",
                "guard": {"var": "disconnected", "op": "==", "value": True},
                "output_events": [], "variable_updates": {},
                "rfc_evidence": "RFC 4253 section 11"}},
            {"status": "proposed", "candidate": {  # corrected on feedback
                "kind": "add_guard", "event": "KexInit",
                "guard": {"var": "disconnected", "op": "==", "value": False},
                "rfc_evidence": ["RFC 4253 section 11"]}},
        ]
        asked = []

        class _RepairBackend:
            name = "repair"
            model = "test"
            temperature = 0.0

            def complete_json(self, template_id, payload):
                asked.append(payload)
                return answers[len(asked) - 1]

        log = LLMCallLog(None)
        result = LLMAuditor(_RepairBackend(), self.schemas_dir, log).propose_refinement(
            self._ctx())
        self.assertEqual(result["status"], "proposed")
        self.assertEqual(result["candidate"]["kind"], "add_guard")
        self.assertEqual(result["candidate"]["rfc_evidence"],
                         "RFC 4253 section 11")  # list joined at the boundary
        self.assertEqual(len(asked), 2)
        self.assertIn("validation_feedback", asked[1])
        self.assertIn("add_guard", asked[1]["validation_feedback"])
        self.assertEqual([r["decision"] for r in log.records],
                         ["unresolved", "proposed-after-repair"])

    def test_second_failure_stays_unresolved(self):
        class _AlwaysBadBackend:
            name = "bad"
            model = "test"
            temperature = 0.0

            def complete_json(self, template_id, payload):
                return {"status": "proposed", "candidate": {
                    "kind": "add_transition", "event": "KexInit",
                    "guard": None, "output_events": [], "rfc_evidence": ""}}

        log = LLMCallLog(None)
        result = LLMAuditor(_AlwaysBadBackend(), self.schemas_dir, log).propose_refinement(
            self._ctx())
        self.assertEqual(result["status"], "unresolved")
        self.assertIn("re-ask", result["reason"])
        self.assertEqual(len(log.records), 2)  # bounded: exactly one retry

    def test_model_declined_is_respected_without_retry(self):
        class _DecliningBackend:
            name = "decline"
            model = "test"
            temperature = 0.0
            calls = 0

            def complete_json(self, template_id, payload):
                _DecliningBackend.calls += 1
                return {"status": "unresolved", "reason": "not enough context"}

        log = LLMCallLog(None)
        result = LLMAuditor(_DecliningBackend(), self.schemas_dir, log).propose_refinement(
            self._ctx())
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["reason"], "not enough context")
        self.assertEqual(_DecliningBackend.calls, 1)  # no retry on a decline


class TestAuditSchemaConditionals(unittest.TestCase):
    """The schema must accept an unresolved finding with an empty rfc_clause
    (insufficient context is a legitimate outcome, not a validation error),
    while a substantive judgment without a cited clause still fails."""

    def setUp(self):
        import json
        import os
        import sys

        import jsonschema

        self.jsonschema = jsonschema
        project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(project, "src"))
        with open(os.path.join(project, "schemas", "audit.schema.json"), encoding="utf-8") as fh:
            self.schema = json.load(fh)

    def _finding_dict(self, judgment, rfc_clause, future_effect="none", candidate=None):
        from refinefsm.ir import AuditFinding

        return AuditFinding(
            source_location="f.py:fn:1",
            condition="len < MIN",
            observed_result="INVALID_LENGTH",
            rfc_clause=rfc_clause,
            compliance_judgment=judgment,
            future_effect=future_effect,
            evidence=["source:f.py:fn:1-2"],
            refinement_candidate=candidate,
        ).to_dict()

    def test_unresolved_with_empty_clause_is_valid(self):
        self.jsonschema.validate(self._finding_dict("unresolved", ""), self.schema)

    def test_violation_with_empty_clause_is_invalid(self):
        with self.assertRaises(self.jsonschema.ValidationError):
            self.jsonschema.validate(self._finding_dict("violation", ""), self.schema)

    def test_violation_with_short_clause_is_invalid(self):
        with self.assertRaises(self.jsonschema.ValidationError):
            self.jsonschema.validate(self._finding_dict("violation", "RFC"), self.schema)

    def test_non_none_future_effect_requires_candidate(self):
        # the escalation contract is symmetric in the schema: a future effect
        # without a machine-checkable candidate cannot escalate (doc 6.5)
        with self.assertRaises(self.jsonschema.ValidationError):
            self.jsonschema.validate(
                self._finding_dict("violation", "RFC 8446 section 4.1",
                                   future_effect="caller-control-flow"),
                self.schema)

    def test_compliant_contradiction_is_invalid(self):
        # glm-5.1 once judged compliant with future_effect=output and no
        # candidate: a compliant local difference has no model effect
        with self.assertRaises(self.jsonschema.ValidationError):
            self.jsonschema.validate(
                self._finding_dict("compliant", "RFC 8446 section 4.1",
                                   future_effect="output"),
                self.schema)


class _EffectPhrasingBackend(DeterministicBackend):
    """glm-5.1 phrased the over-limit violation's future effect as
    caller-control-flow instead of output, the candidate's outputs as an
    internal error code (ERR_TOO_LONG) instead of the replayed protocol
    output, and its guard as an opaque source-level string; a substantively
    correct judgment must not be lost to phrasing."""

    name = "effect-phrase-mock"
    model = "mock-rules-1.0"
    effect = "caller-control-flow"

    def _audit(self, p):
        result = super()._audit(p)
        if result.get("compliance_judgment") == "violation":
            result["future_effect"] = self.effect
            if result.get("refinement_candidate"):
                result["refinement_candidate"]["output_events"] = ["ERR_TOO_LONG"]
                result["refinement_candidate"]["guard"] = "length > 16640"
        return result


class TestEscalationGateSymmetry(unittest.TestCase):
    """Regression: the escalation gate used to accept only
    future_effect=='output', so a correct caller-control-flow violation was
    audited but never escalated (live glm-5.1 run: defects 2/3,
    probe-not-escalated). Doc 6.5: any non-'none' future effect escalates;
    escalated transitions carry the replayed outputs, so a candidate phrasing
    its outputs as non-protocol names still re-fires as a defect. All three
    enum values are pinned: dropping one from _ESCALATION_EFFECTS (or the
    schema enum) must fail here."""

    def _run_with_effect(self, effect):
        import os
        import shutil
        import sys
        import tempfile
        from unittest.mock import patch

        project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(project, "src"))
        import refinefsm.pipeline as pl

        backend = _EffectPhrasingBackend()
        backend.effect = effect
        out_dir = tempfile.mkdtemp(prefix="refinefsm-esc-")
        try:
            def fake_make_auditor(cfg, run_dir, schemas_dir):
                return LLMAuditor(
                    backend, schemas_dir,
                    LLMCallLog(os.path.join(run_dir, "llm_calls.jsonl")),
                )

            with patch.object(pl, "make_auditor", fake_make_auditor):
                return pl.Pipeline(
                    os.path.join(project, "configs", "target.yaml"),
                    os.path.join(project, "configs", "properties.yaml"),
                    out_dir, run_id="test_esc",
                ).run()
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_any_non_none_future_effect_escalates(self):
        for effect in ("persistent-state", "caller-control-flow", "output"):
            with self.subTest(future_effect=effect):
                result = self._run_with_effect(effect)
                self.assertEqual(len(result.defects), 3,
                                 f"{effect} violation must still escalate: {result.defects}")
                self.assertEqual(result.unresolved, [])
                violations = [f for f in result.audit_findings
                              if f.compliance_judgment == "violation"]
                self.assertEqual(len(violations), 1)
                self.assertEqual(violations[0].future_effect, effect)
                # the escalated transition records the replayed protocol
                # output, not the candidate's internal error code
                escalated = [t for t in result.final_model.transitions
                             if t.input_event == "InvalidRecord"
                             and t.validation_status == "verified"]
                self.assertTrue(escalated)
                self.assertTrue(all("data_processed" in t.output_events for t in escalated),
                                f"escalated outputs must come from replay: {escalated}")


class TestExplainClassification(unittest.TestCase):
    """Stage 5: the LLM explains the deterministic classification after the
    fact; the explanation is recorded for auditability, never changes the
    category, and degrades to a note on backend failure."""

    def setUp(self):
        import os
        project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.schemas_dir = os.path.join(project, "schemas")

    def test_deterministic_backend_quotes_the_rule(self):
        auditor = LLMAuditor(DeterministicBackend(), self.schemas_dir, LLMCallLog(None))
        out = auditor.explain_classification({
            "counterexample_id": "cex-1",
            "classification": {
                "category": "persistent-data",
                "details": {"rule": "2a-property-requires-persistent-predicate"},
                "evidence": ["trace anchored to functions ['handle_record']"],
            },
        })
        self.assertIn("2a-property-requires-persistent-predicate", out["explanation"])
        self.assertIn("persistent-data", out["explanation"])
        self.assertIn("trace anchored", out["explanation"])  # quotes payload only
        self.assertEqual(out["extra_evidence"], [])
        self.assertEqual(len(auditor.log.records), 1)  # logged like every call

    def test_backend_error_degrades_to_a_note(self):
        auditor = LLMAuditor(_FailingBackend(), self.schemas_dir, LLMCallLog(None))
        out = auditor.explain_classification({"classification": {"category": "x"}})
        self.assertIn("backend-error", out["explanation"])
        self.assertEqual(out["extra_evidence"], [])


if __name__ == "__main__":
    unittest.main()
