"""Pipeline orchestration (doc section 5 method flow / stages 0-8).

    RFC + source + config + traces
        -> control-location mapping -> initial model
        -> property check produces counterexamples
        -> counterexample mapping + classification (triage)
             control-stage / persistent-data  -> refinement candidate
                 -> symbolic check + real replay -> refine, re-verify
             local-return                     -> LLM compliance audit
                 -> evidence-backed audit record (escalates if it has
                    future observable effect)
        -> iterate with immutable snapshots, dedupe and budget.

The first-round validation question (doc section 15): can the triage
correctly separate "local differences that only need an audit" from "future
behavior differences that must be kept in the model"?
"""

from __future__ import annotations

import ast
import datetime
import os
import re
import subprocess
import time
from typing import Any, Dict, List, Optional

from .classifier import Classifier
from .code_index import PythonCodeIndexer
from .counterexample import (
    ModelChecker,
    ProbePlan,
    export_nuxmv,
    plan_probes,
    synthesize_probes,
)
from .ir import (
    AuditFinding,
    Counterexample,
    EvidenceStore,
    Model,
    PredicateEngine,
    stable_hash,
)
from .llm_auditor import AuditContext, LLMAuditor, RefinementContext, make_auditor
from .model_builder import ModelBuilder
from .property_engine import PropertyEngine, PropertyInstance
from .protocol_mapper import ProtocolMapper
from .refiner import Refiner
from .repo_adapter import RepoAdapter, TargetConfig
from .reporting import RunReporter, append_runs_csv, write_json
from .validator import Validator


class RunResult:
    def __init__(self) -> None:
        self.run_id: str = ""
        self.run_dir: str = ""
        self.final_model: Optional[Model] = None
        self.defects: List[Dict[str, Any]] = []
        self.audit_findings: List[AuditFinding] = []
        self.unresolved: List[Dict[str, Any]] = []
        self.counterexamples: List[Counterexample] = []
        self.stats: Dict[str, Any] = {}


def _read_file_slice(path: str, line_start: int, line_end: int) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    lo = max(1, line_start)
    hi = min(len(lines), max(line_end, line_start))
    return "".join(lines[lo - 1:hi])


def _function_slice(path: str, function: str, line_start: int, line_end: int) -> Dict[str, Any]:
    return {
        "file": path,
        "function": function,
        "line_start": line_start,
        "line_end": line_end,
        "text": _read_file_slice(path, line_start, line_end),
    }


# future effects that make a local-return audit finding model-relevant: the
# difference survives this call (it changes later protocol behavior, the
# caller's control flow, or a later output), so it must enter the FSM even
# though the difference itself was observed as a return value (doc 6.5).
_ESCALATION_EFFECTS = {"persistent-state", "caller-control-flow", "output"}


def _canonical_evidence(cited: Any, fallback: str, clause_keys) -> str:
    """Stage 7 boundary for clause citations entering the model: identity
    must not depend on how the model PHRASED its citation. Live glm-5.1 cited
    the same escalation as "clause-id: paraphrase" in one run and as
    clause-less prose ("a record whose major version differs is not a defined
    TLS record...") in the next - each phrasing a different model hash. A
    candidate citation survives only as the known excerpt keys it references
    (wherever they appear in the text); a citation naming no known clause
    falls back to the authoritative clause of the property/finding, which was
    itself evidence-checked at audit time. With no fallback either, the
    citation passes through verbatim rather than being invented away."""
    text = str(cited or "").strip()
    keys = [k for k in (clause_keys or ()) if k and k in text]
    if keys:
        return "; ".join(dict.fromkeys(keys))
    return str(fallback or "").strip() or text


def _mark_applied_guard(refiner, last: Dict[str, Any], violated: bool) -> Optional[str]:
    """Mark the transitions an ``add_guard`` touched with the replay verdict
    (backlog 3.3): transitions the refiner already judged ``dead-guard``
    (UNSAT after conjoining) keep that mark — overwriting it with
    verified/violated would hide the liveness finding. Returns the dead
    event name when the guard killed EVERY transition on the event, for the
    caller to record as an honest unresolved item; ``None`` otherwise
    (including for non-add_guard changelog entries)."""
    if last.get("action") != "add_guard":
        return None
    dead = set(last.get("dead_transitions") or [])
    for tid in last.get("transitions", []):
        if tid not in dead:
            refiner.set_transition_status(
                tid, "violated_in_impl" if violated else "verified")
    if last.get("dead_event"):
        return str(last["dead_event"])
    return None


class Pipeline:
    def __init__(
        self,
        target_yaml: str,
        properties_yaml: str,
        out_root: str,
        schemas_dir: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> None:
        here = os.path.dirname(os.path.abspath(__file__))  # src/refinefsm
        project = os.path.dirname(os.path.dirname(here))
        self.schemas_dir = schemas_dir or os.path.join(project, "schemas")
        self.cfg = TargetConfig.from_yaml(target_yaml)
        self.properties_yaml = properties_yaml
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id or f"{ts}_{self.cfg.name}"
        self.run_dir = os.path.join(out_root, self.run_id)
        self.evidence = EvidenceStore()
        # defect dedupe, run()-local: a confirmed-defect trace that still
        # violates the refined model re-enters the recheck path every further
        # iteration; it records ONCE and later re-confirmations become
        # evidence lines on that record (never duplicate defect entries)
        self._defects_by_key: Dict[str, Dict[str, Any]] = {}

    # -- small helpers ------------------------------------------------------------

    def _make_classifier(self, model: Model, index, engine: PredicateEngine) -> Classifier:
        """Classifier with the target's triage vocabulary (phase variable,
        reject-class outputs) from config - not hardcoded target terms."""
        t = self.cfg.triage or {}
        return Classifier(
            model, index, engine,
            phase_var=t.get("phase_var", "phase"),
            reject_outputs=t.get("reject_outputs"),
        )

    def _abl(self, switch: str) -> bool:
        """Ablation switches for the experiment matrix (doc 9.4): absent or
        true = enabled. Disabled paths skip their stage and mark the object
        ``skipped-*``; they never fake convergence or unresolved failures -
        the measurably reduced outcome IS the ablation signal."""
        return bool((self.cfg.ablation or {}).get(switch, True))

    def _explain_classification(self, auditor: LLMAuditor, cex: Counterexample,
                                cls) -> None:
        """Stage 5: after the deterministic rules decide, the LLM explains the
        classification. The explanation is recorded for auditability only -
        it never changes the category and never enters the evidence chain
        (doc 7.3: LLM output is a proposal, not evidence)."""
        try:
            out = auditor.explain_classification({
                "counterexample_id": cex.id,
                "property_id": cex.property_id,
                "classification": cls.to_dict(),
                "events": cex.events,
            })
        except Exception as e:  # explanation is best-effort, never fatal
            out = {"explanation": f"explain-call-failed:{e}", "extra_evidence": []}
        cls.details["llm_explanation"] = str(out.get("explanation", ""))
        extra = [e for e in out.get("extra_evidence", []) if isinstance(e, str)]
        if extra:
            cls.details["llm_extra_evidence"] = extra

    def _observed_output_events(self, replay_trace: List[Dict[str, Any]],
                                model) -> List[str]:
        """Output EVENTS from a replay trace, for model-facing lists
        (transition output_events): observed values filtered to the target's
        declared output vocabulary, so sibling observables (version '9,9',
        length 20000) never enter the model; empty means the caller falls
        back to the candidate's outputs."""
        vocab = {m.get("event") for m in (self.cfg.event_map_outputs or [])
                 if m.get("event")}
        vocab |= {o for t in model.transitions for o in t.output_events}
        return [v for v in self._observed_outputs(replay_trace) if v in vocab]

    @staticmethod
    def _translate_source_guard(guard: str, model) -> Optional[Dict[str, Any]]:
        """A source-level string guard from an LLM refinement candidate
        ("length > 16640") references fields by their source names; kept as a
        string it would enter the model as an opaque always-enabled predicate.
        When the condition names exactly one declared model variable or input
        field, translate it to a structured predicate - the same translation
        the escalation path applies from the probe's audit config. Anything
        else passes through unchanged (feasibility then judges it honestly)."""
        m = re.match(
            r"^\s*([A-Za-z_]\w*)\s*(==|!=|>=|<=|>|<)\s*"
            r"(-?\d+(?:\.\d+)?|'[^']*'|\"[^\"]*\")\s*$", str(guard))
        if m is None:
            return None
        name, op, lit = m.groups()
        if name not in model.variables and name not in model.input_fields:
            return None
        if lit[0] in "'\"":
            value: Any = lit[1:-1]
        else:
            value = float(lit) if "." in lit else int(lit)
        return {"field": name, "op": op, "value": value}

    def _vendored_function_slice(self, rel_file: str,
                                 qualname: str) -> Optional[Dict[str, Any]]:
        """Locate one function in a vendored source file (config-relative
        path, "Class.method" or bare function name) and return its slice with
        the config-relative POSIX path as ``file`` - identity-stable across
        hosts/containers, unlike the absolute paths used for IO."""
        base = self.cfg.base_dir or os.getcwd()
        path = rel_file if os.path.isabs(rel_file) else os.path.normpath(
            os.path.join(base, rel_file))
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=path)
        except (OSError, SyntaxError):
            return None
        cls_name, _, fn_name = qualname.partition(".")
        node = None
        for top in tree.body:
            if cls_name and fn_name and isinstance(top, ast.ClassDef):
                if top.name != cls_name:
                    continue
                for sub in top.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and sub.name == fn_name:
                        node = sub
                        break
            elif not fn_name and isinstance(top, (ast.FunctionDef,
                                                  ast.AsyncFunctionDef)) \
                    and top.name == cls_name:
                node = top
            if node is not None:
                break
        if node is None:
            return None
        return {
            "file": rel_file.replace(os.sep, "/"),
            "function": qualname,
            "line_start": node.lineno,
            "line_end": node.end_lineno,
            "text": _read_file_slice(path, node.lineno, node.end_lineno),
        }

    def _implementation_anchor_slices(self, observed: List[str]) -> List[Dict[str, Any]]:
        """Backlog 2.4: vendored-source audit anchors. The index covers the
        harness only - for adapter targets the real implementation's decision
        sites live in vendored files the single-file call graph never reaches
        (it drops recvRecord), so the auditor was shown the adapter slice but
        never the code that actually made the protocol decision, and the
        audit was effectively RFC-vs-adapter. Config-declared anchors attach
        the real implementation source for the OBSERVED outcome to the audit
        context (e.g. the version-fields-are-parsed-but-never-validated locus
        for accepted records, the 18432 ciphertext check for overflows); the
        harness slice stays in the context as the observation instrument."""
        out: List[Dict[str, Any]] = []
        seen = set()
        for rule in (getattr(self.cfg, "audit_anchors", None) or []):
            match = rule.get("match_outputs") or []
            if match and not any(o in match for o in observed):
                continue
            for a in rule.get("anchors") or []:
                key = (a.get("file", ""), a.get("function", ""))
                if not key[0] or key in seen:
                    continue
                sl = self._vendored_function_slice(key[0], key[1])
                if sl is None:
                    continue
                seen.add(key)
                sl["anchor_reason"] = str(a.get("why", ""))
                out.append(sl)
        return out

    def _tool_sha(self) -> str:
        """RefineFSM's own git revision, so a runs.csv row can be tied to the
        code that produced it (the target's source_version says nothing about
        the tool; llm_calls drifted 5->10 across tool changes with only
        timestamps to tell them apart)."""
        root = os.path.dirname(os.path.abspath(self.cfg.base_dir))
        try:
            out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 cwd=root, capture_output=True, text=True, timeout=5)
            return out.stdout.strip() or "unknown"
        except Exception:
            return "unknown"

    def _load_rfc_excerpts(self) -> Dict[str, Any]:
        """Curated excerpts keyed by RFC clause (doc 6.2). Multiple targets
        share configs/: a per-target file (rfc_excerpts_<name>.yaml) wins over
        the generic fallback. An LLM-backend config copy (name demo-x-llm)
        resolves to its base target's excerpts - the generic fallback would
        silently hand the auditor the WRONG protocol's clauses."""
        candidates = [f"rfc_excerpts_{self.cfg.name}.yaml"]
        if self.cfg.name.endswith("-llm"):
            candidates.append(f"rfc_excerpts_{self.cfg.name[:-4]}.yaml")
        candidates.append("rfc_excerpts.yaml")
        for name in candidates:
            path = os.path.join(self.cfg.base_dir, name)
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as fh:
                    return yaml_safe(fh)
        return {}

    @staticmethod
    def _prop_by_id(props: List[PropertyInstance], pid: str) -> Optional[PropertyInstance]:
        for p in props:
            if p.id == pid:
                return p
        return None

    def _observed_outputs(self, replay_trace: List[Dict[str, Any]]) -> List[str]:
        """Protocol observables from a replay trace: every key the target
        declared observable (replay.observable_keys), 'out' first. Defect
        confirmation, triage and escalation all compare against these;
        reading only 'out' would silently yield [] for a driver reporting
        the observable under another declared key."""
        keys = ["out"] + [k for k in (self.cfg.observable_keys or []) if k != "out"]
        out: List[str] = []
        for step in replay_trace:
            for key in keys:
                v = step.get(key)
                if v:
                    out.append(str(v))
        return out

    # -- main ------------------------------------------------------------------------

    def run(self) -> RunResult:
        _t0 = time.perf_counter()
        res = RunResult()
        self._defects_by_key = {}  # a second run() on this instance starts clean
        res.run_id = self.run_id
        res.run_dir = self.run_dir
        os.makedirs(self.run_dir, exist_ok=True)
        cfg = self.cfg

        # stage 0: pin target
        repo = RepoAdapter(cfg)
        problems = repo.verify()
        if problems:
            raise RuntimeError(f"target verification failed: {problems}")
        manifest = repo.manifest()
        manifest.update({
            "run_id": self.run_id,
            "properties": os.path.basename(self.properties_yaml),
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        })
        self.evidence.add("model", location="manifest",
                          content=str({k: manifest[k] for k in ("target", "source_version")}))

        # stage 2: source index (bounded call range around the entry); the
        # canonical config-relative path keeps identity independent of the
        # checkout location (final_model_hash must be host-independent)
        triage_cfg = cfg.triage or {}
        index = PythonCodeIndexer(
            emitter_prefixes=triage_cfg.get("emitter_prefixes"),
        ).index_file(
            cfg.entry_file, cfg.entry_function, cfg.scope_depth,
            canon_path=cfg.entry_file_rel or None)
        self.evidence.add(
            "source", location=cfg.entry_file,
            content=f"indexed {len(index.functions)} functions around entry "
                    f"{cfg.entry_function} (scope_limited={index.scope_limited})",
        )

        # mapping + stage 3: initial model
        pmap = ProtocolMapper(index, cfg, self.evidence).build()
        builder = ModelBuilder(index, pmap, cfg, self.evidence)
        # import-constant folding disclosure: which cross-module constants
        # folded into the rendered conditions, and which in-tree imports
        # could NOT be folded (single hop, same source tree) - surfaced in
        # build_notes.json, never hidden
        if index.import_constants:
            builder.notes.add(
                "import constants folded (single hop, vendored-first): "
                f"{sorted(index.import_constants)}")
        if index.unresolved_imports:
            builder.notes.add(
                f"import constants unresolved: {index.unresolved_imports}")
        model = builder.build()
        engine = PredicateEngine(model.variables, model.input_fields)
        unanchored = [b.event.name for b in pmap.events if not b.anchored]
        if unanchored:
            builder.notes.add(f"events without source anchor: {unanchored}")
        # honesty note: response outputs declared in the target config that
        # never occur in the initial model (e.g. a fall-through ignore with no
        # carrier branch to lift) - surfaced in build_notes.json, never hidden
        model_outputs = {o for t in model.transitions for o in t.output_events}
        unmapped_outputs = sorted(
            e for e in (row.get("event") for row in cfg.event_map_outputs)
            if e and e not in model_outputs)
        if unmapped_outputs:
            builder.notes.add(f"outputs without model occurrence: {unmapped_outputs}")

        # stage 4: properties, auditor, validator, refiner
        props = PropertyEngine(self.properties_yaml).instantiate(model, engine)
        auditor = make_auditor(cfg, self.run_dir, self.schemas_dir)
        validator = Validator(repo, index, self.run_dir)
        rfc_excerpts = self._load_rfc_excerpts()
        # canonical clause keys travel into the refiner so evidence citations
        # normalize to the bare key (model identity must not depend on LLM
        # citation phrasing)
        refiner = Refiner(model, cfg.max_iterations, clause_keys=set(rfc_excerpts))

        all_cex: List[Counterexample] = []
        audit_findings: List[AuditFinding] = []
        defects: List[Dict[str, Any]] = []
        triage_counts: Dict[str, int] = {}
        audit_counts = {"compliant": 0, "violation": 0, "unresolved": 0}
        # handwritten plans + probes SYNTHESIZED from the excerpt limits
        # (backlog 2.1: the witness shape is machine-found, never authored);
        # the audit anchor resolves against THIS target's entry function
        # (target #4 exposed the 2.1-era "handle_record" hardcode)
        probes = plan_probes(props) + synthesize_probes(
            props, rfc_excerpts, entry_function=cfg.entry_function)
        probes_done = False
        checker: Optional[ModelChecker] = None

        # stage 8 loop
        converged = False
        while refiner.budget_left():
            refiner.iteration += 1
            self._write_snapshot(refiner.current)
            classifier = self._make_classifier(refiner.current, index, engine)
            checker = ModelChecker(refiner.current, props, engine, cfg.max_depth)
            cexs = checker.check()
            new_work = False

            for cex in cexs:
                all_cex.append(cex)
                if refiner.ever_seen(cex.dedupe_key):
                    # triaged at an earlier model version and the trace still
                    # violates: the implementation deviates from the refined
                    # (spec-conform) model -> confirmed defect via replay
                    prop = self._prop_by_id(props, cex.property_id)
                    forbidden = prop.forbid_outputs if prop else []
                    if not self._abl("validation"):
                        # no-validation ablation (backlog 2.6): skip the
                        # confirmation replay and let the defect decision
                        # ride the checker's predicted outputs - exactly the
                        # claim the replay gate exists to certify. Claims are
                        # recorded as claimed-without-replay (never as
                        # confirmed), so the false-defect rate this ablation
                        # measures cannot masquerade as confirmation.
                        if any(o in forbidden for o in cex.outputs):
                            self._record_defect(
                                defects, cex, prop, None,
                                "re-fired-after-refinement",
                                confirmed_by="model-prediction")
                            cex.status = "claimed-defect-no-validation"
                        else:
                            cex.status = "recheck-prediction-clean"
                            refiner.record_unresolved({
                                "kind": "recheck-unclaimed-no-validation",
                                "cex": cex.id,
                            })
                        refiner.mark_processed(cex.dedupe_key)
                        continue
                    replay = validator.replay(cex.events)
                    cex.replay = {
                        "reproduced": replay.reproduced,
                        "runs": 2 if replay.replayed else 0,
                        "observable_trace": replay.replay_trace,
                        "log": "; ".join(replay.evidence),
                    }
                    observed = self._observed_outputs(replay.replay_trace)
                    if replay.ok and replay.reproduced and any(o in forbidden for o in observed):
                        self._record_defect(defects, cex, prop, validator,
                                            "re-fired-after-refinement")
                        cex.status = "confirmed-defect"
                    else:
                        cex.status = "replay-failed"
                        refiner.record_unresolved({
                            "kind": "recheck-replay-failed", "cex": cex.id,
                            "category": replay.failure_category,
                        })
                    refiner.mark_processed(cex.dedupe_key)
                    continue

                prop = self._prop_by_id(props, cex.property_id)
                replay = validator.replay(cex.events)
                cex.replay = {
                    "reproduced": replay.reproduced,
                    "runs": 2 if replay.replayed else 0,
                    "observable_trace": replay.replay_trace,
                    "log": "; ".join(replay.evidence),
                }
                if not replay.ok or not replay.reproduced:
                    cex.status = "replay-failed"
                    refiner.record_unresolved({
                        "kind": "counterexample-replay-failed", "cex": cex.id,
                        "category": replay.failure_category,
                        "detail": "; ".join(replay.evidence),
                    })
                    refiner.mark_processed(cex.dedupe_key)
                    continue
                observed = self._observed_outputs(replay.replay_trace)
                cls = classifier.classify(cex, prop, observed)
                cex.classification = cls.category
                cex.classification_evidence = cls.evidence
                self._explain_classification(auditor, cex, cls)
                triage_counts[cls.category] = triage_counts.get(cls.category, 0) + 1
                refiner.mark_processed(cex.dedupe_key)

                if cls.category in ("persistent-data", "control-stage"):
                    if not self._abl("refinement"):
                        cex.status = "skipped-refinement"
                        continue
                    handled = self._refine_path(
                        cex, cls, prop, index, refiner, auditor, validator, engine,
                        rfc_excerpts, observed, defects, refiner.unresolved,
                    )
                    new_work = new_work or handled
                elif cls.category == "local-return":
                    if not self._abl("audit"):
                        cex.status = "skipped-audit"
                        continue
                    handled = self._audit_path(
                        cex, cls, prop, index, refiner, auditor, validator, engine,
                        rfc_excerpts, replay, audit_findings, audit_counts,
                        refiner.unresolved, probe_plan=None,
                    )
                    new_work = new_work or handled
                else:
                    refiner.record_unresolved({
                        "kind": "classification", "cex": cex.id,
                        "category": cls.category, "detail": "; ".join(cls.evidence),
                    })

            # probes: the test-generator side of doc 6.3, run once
            if not probes_done:
                probes_done = True
                if self._abl("probes"):
                    for plan in probes:
                        handled = self._run_probe(
                            plan, props, index, pmap, refiner, auditor, validator, engine,
                            rfc_excerpts, all_cex, audit_findings, audit_counts,
                            triage_counts, defects,
                        )
                        new_work = new_work or handled

            if not new_work:
                converged = True
                break

        if not refiner.budget_left() and not converged:
            # budget exhaustion is surfaced, never reported as convergence —
            # but a run that converged ON the final permitted iteration
            # converged, and must not be flagged (the loop-exit reason, not
            # the bare counter, decides)
            refiner.record_unresolved({
                "kind": "budget-exhausted",
                "detail": f"iteration budget {cfg.max_iterations} reached with work still pending",
            })

        final_model = refiner.current
        # final overwrite of the last version file carries the final
        # validation statuses; earlier version files stay write-once
        write_json(os.path.join(self.run_dir, f"model_v{final_model.version}.json"),
                   final_model.to_dict())

        # stage 3 export for external mature checkers (nuXmv / others)
        smv_dir = os.path.join(self.run_dir, "nuxmv")
        os.makedirs(smv_dir, exist_ok=True)
        with open(os.path.join(smv_dir, "model.smv"), "w", encoding="utf-8") as fh:
            fh.write(export_nuxmv(final_model))

        reporter = RunReporter(self.run_dir, self.evidence)
        # stats count actual replays only; validation_runs.jsonl carries the
        # full ordered stage-7 chain (anchor/feasibility checks included)
        all_validation = validator.dump_all()
        replay_runs = [r for r in all_validation if r.get("kind") == "replay"]
        reproduced = sum(1 for r in replay_runs if r.get("reproducible"))
        stats = {
            "triage": triage_counts,
            "counterexamples_total": len(all_cex),
            "confirmed_defects": len(defects),
            # no-validation ablation (backlog 2.6): defects claimed from
            # model predictions without the replay-confirmation gate
            # (always 0 while validation is enabled)
            "defects_unconfirmed": sum(1 for d in defects
                                       if d.get("confirmed_by", "replay") != "replay"),
            "audit_findings": len(audit_findings),
            "audit_compliant": audit_counts.get("compliant", 0),
            "audit_violation": audit_counts.get("violation", 0),
            "audit_unresolved": audit_counts.get("unresolved", 0),
            "replay_runs": len(replay_runs),
            "replay_reproduced": reproduced,
            "llm_calls": len(auditor.log.records),
            # calls rescued by the bounded repair rounds (parse-error re-ask,
            # candidate rejection re-ask, audit schema re-ask) - a repair
            # frequency, not a success rate
            "llm_repairs": sum(1 for r in auditor.log.records
                               if str(r.get("decision", "")).endswith("-after-repair")),
            "backend": cfg.llm.get("backend", "deterministic"),
            "model": cfg.llm.get("model", ""),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in auditor.log.records),
            "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in auditor.log.records),
            "duration_s": round(time.perf_counter() - _t0, 1),
            "checker": {
                "iterations": refiner.iteration,
                "snapshots": len(refiner.snapshots),
                "states_explored": (checker.stats if checker else {}).get("states_explored", 0),
                "transition_instances": (checker.stats if checker else {}).get("transition_instances", 0),
                # under-exploration disclosures (doc stage 2: incomplete
                # analysis is marked, never silent)
                "domain_truncated_fields": (checker.stats if checker else {}).get("domain_truncated_fields", []),
                "domain_exit_prunes": (checker.stats if checker else {}).get("domain_exit_prunes", 0),
            },
            "iterations": refiner.iteration,
            # which stages were disabled for this run (doc 9.4 ablations);
            # empty dict = full system
            "ablation": {k: bool(v) for k, v in (cfg.ablation or {}).items()},
        }
        artifacts = {
            "final_model": final_model,
            "counterexamples": all_cex,
            "audit_findings": audit_findings,
            "validation_runs": all_validation,
            "defects": defects,
            "unresolved": refiner.unresolved,
            "properties": props,
            "model_history": refiner.history_summary(),
            "changelog": refiner.changelog,
            "build_notes": builder.notes.notes,
            "stats": stats,
            "manifest": manifest,
        }
        reporter.write_all(artifacts)
        csv_path = os.path.join(os.path.dirname(self.run_dir.rstrip(os.sep)) or ".", "runs.csv")
        append_runs_csv(csv_path, {
            "run_id": self.run_id,
            "ts": manifest["ts"],
            "target": cfg.name,
            "protocol": cfg.protocol,
            "implementation": cfg.implementation,
            "source_version": cfg.commit,
            "iterations": refiner.iteration,
            "final_model_version": final_model.version,
            "final_model_hash": final_model.version_hash,
            "states": len(final_model.states),
            "transitions": len(final_model.transitions),
            "counterexamples": len(all_cex),
            "confirmed_defects": len(defects),
            "audit_findings": len(audit_findings),
            "unresolved": len(refiner.unresolved),
            "replay_runs": len(replay_runs),
            "reproduced_rate": (reproduced / len(replay_runs)) if replay_runs else "",
            "llm_calls": len(auditor.log.records),
            "backend": cfg.llm.get("backend", "deterministic"),
            "model": cfg.llm.get("model", ""),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in auditor.log.records),
            "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in auditor.log.records),
            "duration_s": round(time.perf_counter() - _t0, 1),
            "tool_sha": self._tool_sha(),
        })

        res.final_model = final_model
        res.defects = defects
        res.audit_findings = audit_findings
        res.unresolved = refiner.unresolved
        res.counterexamples = all_cex
        res.stats = stats
        return res

    # -- triage branch 1: refinement ---------------------------------------------------

    def _write_snapshot(self, model: Model) -> None:
        """Write-once per-version snapshot file (doc stage 8): the first
        commit of a version lands on disk immediately; earlier version files
        are never rewritten (the final model file is the one documented
        exception, refreshed with final validation statuses)."""
        path = os.path.join(self.run_dir, f"model_v{model.version}.json")
        if not os.path.exists(path):
            write_json(path, model.to_dict())

    def _refine_path(self, cex, cls, prop, index, refiner, auditor, validator, engine,
                     rfc_excerpts, observed, defects, unresolved) -> bool:
        """Control-stage / persistent-data difference -> LLM refinement
        candidate -> feasibility + replay evidence -> apply to model."""
        # stage 7 step 1: every mapped source location must anchor in the index
        anch = validator.check_source_locations(list(cex.source_locations))
        validator.record_check(
            "source-anchor", f"refine:{cex.id}",
            "pass" if anch.ok else "fail",
            failure_category=anch.failure_category, log="; ".join(anch.evidence),
        )
        if not anch.ok:
            unresolved.append({"kind": "mapping-failed", "cex": cex.id,
                               "detail": "; ".join(anch.evidence)})
            cex.status = "unresolved"
            return False
        for var in cls.persistent_vars:  # stage 7 step 2: static influence
            infl = validator.static_influence(var, cls.regions)
            cls.evidence.extend(infl.evidence)
        src_fn = (cex.source_locations[-1].rsplit(":", 2)[1] if cex.source_locations else "")
        info = index.functions.get(src_fn)
        slice_ = (_function_slice(info.file, info.name, info.line_start, info.line_end)
                  if info else {})
        rctx = RefinementContext(
            question="propose a guard/variable/state refinement preserving this difference",
            counterexample=cex.to_dict(),
            property_info={
                "id": prop.id if prop else cex.property_id,
                "rfc": prop.rfc if prop else "",
                "statement": prop.statement if prop else "",
                "require_guard": prop.require_guard if prop else None,
            },
            model_transitions=[
                t.to_dict() for t in refiner.current.transitions
                if t.input_event == (cex.events[-1]["event"] if cex.events else "")
            ],
            source_slice=slice_,
            rfc_excerpt=rfc_excerpts.get(prop.rfc, {}) if prop else {},
        )
        resp = auditor.propose_refinement(rctx)
        if resp["status"] != "proposed":
            unresolved.append({
                "kind": "refinement-proposal", "cex": cex.id,
                "category": cls.category, "detail": resp.get("reason", "no candidate"),
            })
            cex.status = "unresolved"
            return False
        cand = resp["candidate"]
        if refiner.candidate_seen(cand):
            return False
        event = cand.get("event") or (cex.events[-1]["event"] if cex.events else "")
        guard = cand.get("guard")
        guard_note = ""
        if isinstance(guard, str):
            translated = self._translate_source_guard(guard, refiner.current)
            if translated is not None:
                # disclosed in the changelog reason, never silent (backlog 1.13)
                guard_note = f"; guard translated from source-level '{guard}'"
                guard = translated
        feas = validator.feasibility(refiner.current, engine, guard)  # stage 7 step 3
        validator.record_check(
            "feasibility", f"refine:{cex.id}", "pass" if feas.ok else "fail",
            failure_category=feas.failure_category, log="; ".join(feas.evidence),
        )
        if not feas.ok:
            unresolved.append({
                "kind": "candidate-infeasible", "cex": cex.id,
                "detail": "; ".join(feas.evidence),
            })
            return False
        if cand.get("kind") == "add_guard":
            refiner.apply_guard(
                event, guard,
                _canonical_evidence(cand.get("rfc_evidence", ""),
                                    getattr(prop, "rfc", "") if prop else "",
                                    rfc_excerpts),
                reason=f"triage:{cls.category} cex={cex.id}{guard_note}")
        else:
            refiner.apply_transition(
                event, guard, cand.get("output_events", []),
                _canonical_evidence(cand.get("rfc_evidence", ""),
                                    getattr(prop, "rfc", "") if prop else "",
                                    rfc_excerpts),
                reason=f"triage:{cls.category} cex={cex.id}{guard_note}",
                source_locations=list(cex.source_locations),
            )
        self._write_snapshot(refiner.current)
        # stage 7 steps 4/5: replay on this very trace already told us whether
        # the implementation conforms to the refined (spec-conform) transition.
        # no-validation ablation (backlog 2.6): without the replay oracle the
        # violated determination rides the checker's predicted outputs, and
        # the defect is claimed, never confirmed.
        validated = self._abl("validation")
        forbidden = prop.forbid_outputs if prop else []
        violated = any(o in forbidden for o in (observed if validated else cex.outputs))
        last = refiner.changelog[-1] if refiner.changelog else {}
        dead_event = _mark_applied_guard(refiner, last, violated)
        if dead_event:
            # backlog 3.3 liveness: the applied guard makes the event
            # unfireable on every transition — the refinement stands, but the
            # dead event is an honest unresolved, never a silent kill
            unresolved.append({
                "kind": "dead-event", "cex": cex.id,
                "detail": f"guard '{last.get('guard')}' makes event "
                          f"{dead_event!r} unfireable (all transitions "
                          f"dead-guard); refinement applied, liveness "
                          f"unresolved",
            })
        if last.get("action") == "add_guard":
            if violated:
                self._record_defect(defects, cex, prop, None,
                                    "implementation violates spec-required guard",
                                    extra_evidence=cls.evidence,
                                    confirmed_by="replay" if validated else "model-prediction")
                cex.status = ("confirmed-defect" if validated
                              else "claimed-defect-no-validation")
            else:
                cex.status = "refined"
        else:
            tid = last.get("trace_id")
            if tid:
                refiner.set_transition_status(tid, "verified")
            cex.status = "refined"
        return True

    # -- triage branch 2: local audit -----------------------------------------------------

    def _audit_path(self, cex, cls, prop, index, refiner, auditor, validator, engine,
                    rfc_excerpts, replay, audit_findings, audit_counts, unresolved,
                    probe_plan: Optional[ProbePlan]) -> bool:
        """Local-return difference -> structured compliance audit record
        (stored separately from the FSM). Escalates to refinement when the
        finding has a future observable effect (doc 6.5)."""
        ctx = self._build_audit_context(cex, cls, prop, index, rfc_excerpts,
                                        replay, probe_plan)
        if ctx is None:
            unresolved.append({
                "kind": "audit-context", "cex": getattr(cex, "id", "?"),
                "detail": "could not build audit context",
            })
            return False
        finding = auditor.audit_local_difference(ctx)
        finding.id = f"af-{len(audit_findings) + 1:03d}"
        if replay.validation_run is not None:
            finding.replay_run_id = replay.validation_run.id
        audit_findings.append(finding)
        audit_counts[finding.compliance_judgment] = audit_counts.get(finding.compliance_judgment, 0) + 1
        cand = finding.refinement_candidate
        if (finding.compliance_judgment == "violation"
                and finding.future_effect in _ESCALATION_EFFECTS and cand
                and self._abl("escalation")):
            guard = cand.get("guard")
            if probe_plan is not None:
                # the replay evidence is about THIS probe record, so the
                # escalated transition guards its full field valuation -
                # never the auditor's phrasing of it. This keeps model
                # identity backend-independent (same principle as the
                # replayed-outputs override below and evidence
                # canonicalization) and stops a single-field guard from
                # claiming the varied field generalizes across the others
                # on a multi-field input event.
                fv = dict(probe_plan.fields)
                if len(fv) == 1:
                    f, v = next(iter(fv.items()))
                    guard = {"field": f, "op": "==", "value": v}
                elif fv:
                    guard = {"and": [{"field": f, "op": "==", "value": v}
                                     for f, v in sorted(fv.items())]}
            # the escalated transition's event is model identity and must not
            # ride on the auditor's phrasing either (2.1 pinned this for the
            # guard; the outputs are replay-anchored below): a live run
            # phrased the InvalidPacket over-max probe as
            # "SSH_MSG_CHANNEL_DATA", the property checker could then no
            # longer match the escalated transition to the property's event,
            # and the re-fired-after-refinement defect ledger silently missed
            # the entry (baseline run 20261010_082401: 2/3 defects, F1 0.9
            # against the reference). The counterexample's event IS the
            # model-vocabulary name for this probe; the candidate's label is
            # only a fallback.
            event = (cex.events[-1]["event"] if cex.events
                     else str(cand.get("event") or ""))
            # dedupe on what actually ENTERS the model (event + forced
            # guard), never on the auditor's phrasing of the candidate:
            # the deterministic backend embeds the observed value in its
            # guard (vmaj == 2 / 4 / 0 / 255 - all distinct), while glm-5.1
            # phrased the SPEC value ("vmaj == 3") for every probe against
            # that limit, so textually identical candidates for different
            # probes collapsed into one escalation and the rest died as
            # probe-not-escalated (live run 20261010_015940: 3/5 defects)
            if not refiner.candidate_seen(
                    {"escalation": {"event": event, "guard": guard}}):
                # stage 7 step 3 applies to escalated candidates too: check
                # feasibility before the transition enters the model
                feas = validator.feasibility(refiner.current, engine, guard)
                validator.record_check(
                    "feasibility", f"escalation:{finding.id}",
                    "pass" if feas.ok else "fail",
                    failure_category=feas.failure_category, log="; ".join(feas.evidence),
                )
                if not feas.ok:
                    unresolved.append({
                        "kind": "escalation-infeasible", "finding": finding.id,
                        "cex": cex.id, "detail": "; ".join(feas.evidence),
                    })
                    return False
                # escalation records an observed implementation behavior as a
                # transition (never a bare guard): the replayed trace, not a
                # hypothesis, is the evidence for its outputs. glm-5.1 phrased
                # the over-limit candidate's outputs as an internal error code
                # ("ERR_TOO_LONG"); the replay observed the protocol output
                # ("data_processed") that the property must catch (7.3)
                replayed_outputs = self._observed_output_events(
                    replay.replay_trace, refiner.current)
                outputs = replayed_outputs or list(cand.get("output_events") or [])
                refiner.apply_transition(
                    event,
                    guard,
                    outputs,
                    _canonical_evidence(cand.get("rfc_evidence", ""),
                                        finding.rfc_clause, rfc_excerpts),
                    reason=f"audit-escalation finding={finding.id}",
                    source_locations=[finding.source_location],
                )
                tid = refiner.changelog[-1].get("trace_id")
                if tid:
                    # replay demonstrated this implementation behavior
                    refiner.set_transition_status(tid, "verified")
                self._write_snapshot(refiner.current)
                return True
        return False

    def _build_audit_context(self, cex, cls, prop, index, rfc_excerpts, replay,
                             probe_plan: Optional[ProbePlan]) -> Optional[AuditContext]:
        """Bounded audit input (doc 7.3): the mapped slice, its caller, the
        RFC excerpt, the probe facts and the replay evidence - nothing more."""
        replay_run_id = replay.validation_run.id if replay.validation_run else ""
        observed = self._observed_outputs(replay.replay_trace)
        if probe_plan is not None:
            anchor_fn = probe_plan.audit.get("function", "")
            info = index.functions.get(anchor_fn)
            if info is None:
                return None
            loc = f"{info.canon_file}:{info.name}:{info.line_start}"
            cond_text = probe_plan.audit.get("condition_contains", "")
            with open(info.file, "r", encoding="utf-8") as fh:
                file_lines = fh.readlines()
            for br in info.branches:
                # match against the rendered condition or the raw source line
                # (constant names are substituted in rendered conditions)
                raw_line = file_lines[br.line - 1] if br.line <= len(file_lines) else ""
                if cond_text and (cond_text in br.condition or cond_text in raw_line):
                    loc = f"{info.canon_file}:{info.name}:{br.line}"
                    cond_text = br.condition
                    break
            src_slice = _function_slice(info.file, info.name, info.line_start, info.line_end)
            rfc_excerpt = dict(rfc_excerpts.get(prop.rfc, {})) if prop else {}
            accepted = any(o in probe_plan.expect_forbidden for o in observed)
            boundary_probe = {
                "input_field": probe_plan.audit.get("field", ""),
                "value": probe_plan.audit.get("value"),
                "accepted": accepted,
                "observed_outputs": observed,
                "event": probe_plan.event,
                "model_field": probe_plan.audit.get("model_field", ""),
                "model_value": probe_plan.audit.get("model_value",
                                                    probe_plan.fields.get(
                                                        probe_plan.audit.get("model_field", ""), "")),
                # full input valuation of the probe: the replay evidence is
                # about THIS record shape, and the escalated transition guards
                # exactly it (multi-field events must not claim the varied
                # field alone generalizes across the other fields)
                "fields": dict(probe_plan.fields),
            }
            condition = cond_text or probe_plan.note
            caller_slice = {}
            callers = index.callers(info.name)
            if callers:
                cinfo = index.functions.get(callers[0])
                if cinfo is not None:
                    caller_slice = _function_slice(cinfo.file, cinfo.name,
                                                   cinfo.line_start, cinfo.line_end)
        else:
            loc = cex.source_locations[0] if cex.source_locations else ""
            parts = loc.rsplit(":", 2) if loc else []
            info = index.functions.get(parts[1]) if len(parts) >= 2 else None
            if info is None:
                return None
            src_slice = _function_slice(info.file, info.name, info.line_start, info.line_end)
            rfc_excerpt = dict(rfc_excerpts.get(prop.rfc, {})) if prop else {}
            boundary_probe = {}
            condition = "; ".join(cls.evidence[:1])
            caller_slice = {}
            callers = index.callers(info.name)
            if callers:
                cinfo = index.functions.get(callers[0])
                if cinfo is not None:
                    caller_slice = _function_slice(cinfo.file, cinfo.name,
                                                   cinfo.line_start, cinfo.line_end)
        # the caller-handling phrase names THIS target's reject vocabulary
        # (triage.reject_outputs), not a hardcoded TLS one (7.3: the audit
        # input must not describe caller semantics the target does not have)
        reject_vocab = ", ".join(str(x) for x in (
            (self.cfg.triage or {}).get("reject_outputs") or ("reject", "ignore")))
        return AuditContext(
            question="judge compliance of this local return-value difference and its future effect",
            source_location=loc,
            condition=condition,
            observed_result="; ".join(observed) or "n/a",
            caller_handling=(
                "caller flow differs for this input"
                if getattr(cls, "caller_flow_differs", False)
                else f"single reject-class path (caller treats results "
                     f"uniformly across: {reject_vocab})"
            ),
            source_slice=src_slice,
            caller_slice=caller_slice,
            rfc_excerpt=rfc_excerpt,
            boundary_probe=boundary_probe,
            replay_evidence={"run_id": replay_run_id, "trace": observed},
            model_context={"regions": cls.regions},
            # backlog 2.4: the vendored implementation's own source for this
            # observed outcome (empty for targets without audit_anchors)
            implementation_slices=self._implementation_anchor_slices(observed),
        )

    # -- probes -------------------------------------------------------------------------

    def _run_probe(self, plan: ProbePlan, props, index, pmap, refiner, auditor, validator,
                   engine, rfc_excerpts, all_cex, audit_findings, audit_counts, triage_counts,
                   defects) -> bool:
        """Replay one boundary probe. Flagged probes (forbidden output
        observed) go to classification and audit; clean probes whose distinct
        error codes are local return differences are audited as well (doc 6.5:
        local semantic variations are audit objects, not states)."""
        prop = self._prop_by_id(props, plan.property_id)
        replay = validator.replay([{"event": plan.event, "fields": plan.fields}])
        if not replay.ok or not replay.reproduced:
            refiner.unresolved.append({
                "kind": "probe-replay-failed", "probe": plan.to_dict(),
                "category": replay.failure_category,
            })
            return False
        observed = self._observed_outputs(replay.replay_trace)
        forbidden_hit = [o for o in observed if o in plan.expect_forbidden]
        binding = None
        for b in getattr(pmap, "events", []):
            if b.event.name == plan.event:
                binding = b
                break
        locs = [f"{l.file}:{l.function}:{l.line_start}"
                for l in (binding.source_locations if binding else [])]
        if not locs:
            # backlog 2.1: a raw input event has no carrier branch to anchor
            # (it IS the input space, not an adapter outcome). Anchor the
            # probe at the branches of its audit function whose emitters
            # produced the observed outputs - the processing region the
            # record actually flowed through, so triage classifies a real
            # region instead of reporting an unanchorable event. A
            # fall-through outcome (emitted after the dispatch chain, e.g.
            # accept_other) anchors at function level; the classifier treats
            # a single branch-less function anchor as one region.
            anchor = index.functions.get(plan.audit.get("function", ""))
            if anchor is not None:
                methods = {m for m, ev in (getattr(pmap, "outputs", None) or {}).items()
                           if ev[0] in observed}
                locs = [f"{anchor.canon_file}:{anchor.name}:{br.line}"
                        for br in anchor.branches
                        if methods & set(br.direct_outputs)]
                if not locs:
                    locs = [f"{anchor.canon_file}:{anchor.name}:{anchor.line_end}"]
        cex = Counterexample(
            id=f"probe-{plan.property_id}-{stable_hash(sorted(plan.fields.items()))[:8]}",
            property_id=plan.property_id,
            kind="probe",
            events=[{"event": plan.event, "fields": dict(plan.fields)}],
            outputs=observed,
            source_locations=locs,
            status="open",
            model_version=f"v{refiner.current.version}",
        )
        cex.dedupe(initial_vars={
            name: decl["initial"] for name, decl in refiner.current.variables.items()
        })
        all_cex.append(cex)
        cex.replay = {
            "reproduced": replay.reproduced, "runs": 2,
            "observable_trace": replay.replay_trace,
            "log": str(plan.to_dict()),
        }
        classifier = self._make_classifier(refiner.current, index, PredicateEngine(
            refiner.current.variables, refiner.current.input_fields))
        cls = classifier.classify(cex, prop, observed)
        cex.classification = cls.category
        cex.classification_evidence = cls.evidence
        self._explain_classification(auditor, cex, cls)
        triage_counts[cls.category] = triage_counts.get(cls.category, 0) + 1
        refiner.mark_processed(cex.dedupe_key)
        if not self._abl("audit"):
            cex.status = "skipped-audit"
            return False
        if not forbidden_hit:
            self.evidence.add(
                "replay", location=f"probe:{plan.property_id}",
                content=f"probe {plan.event} {plan.fields} -> {observed} (allowed)",
            )
        if cls.category == "local-return":
            handled = self._audit_path(
                cex, cls, prop, index, refiner, auditor, validator, engine,
                rfc_excerpts, replay, audit_findings, audit_counts,
                refiner.unresolved, probe_plan=plan,
            )
            if forbidden_hit:
                cex.status = "refined" if handled else "unresolved"
                if not handled:
                    refiner.unresolved.append({
                        "kind": "probe-not-escalated", "probe": plan.to_dict(),
                        "detail": "flagged probe but audit did not confirm escalation",
                    })
            else:
                cex.status = "audited"
            return handled
        if forbidden_hit and cls.category in ("persistent-data", "control-stage"):
            # backlog 3.2 Phase B (target #4, the Defragmenter): a probe HIT
            # whose difference lives in persistent state still needs the
            # SPEC judgment - the audit decides whether producing the
            # forbidden output was justified, and escalation records the
            # observed behavior as a model transition exactly as for
            # local-return hits (the full-valuation guard, replay-anchored
            # outputs). Before target #4 no probe ever hit this shape, so
            # these died as probe-triage unresolved records that looked
            # unanchorable; the dead-end routing is what this fixes.
            handled = self._audit_path(
                cex, cls, prop, index, refiner, auditor, validator, engine,
                rfc_excerpts, replay, audit_findings, audit_counts,
                refiner.unresolved, probe_plan=plan,
            )
            cex.status = "refined" if handled else "unresolved"
            if not handled:
                refiner.unresolved.append({
                    "kind": "probe-not-escalated", "probe": plan.to_dict(),
                    "detail": "persistent-state probe hit but audit did not "
                              "confirm escalation",
                })
            return handled
        if forbidden_hit:
            refiner.unresolved.append({
                "kind": "probe-triage", "probe": plan.to_dict(),
                "category": cls.category, "detail": "; ".join(cls.evidence),
            })
        return False

    # -- defects ---------------------------------------------------------------------------

    def _record_defect(self, defects: List[Dict[str, Any]], cex: Counterexample,
                       prop: Optional[PropertyInstance], validator, reason: str,
                       extra_evidence: Optional[List[str]] = None,
                       confirmed_by: str = "replay") -> Dict[str, Any]:
        key = cex.dedupe_key or cex.id
        if key in self._defects_by_key:
            # same trace re-fired at a later model version (weak-guard
            # refinement, sustained other work): one record, the
            # re-confirmation noted as evidence on it
            prior = self._defects_by_key[key]
            prior["evidence"].append(f"re-confirmed[{reason}]: {cex.id}")
            return prior
        defect = {
            "id": f"defect-{len(defects) + 1:03d}",
            "property_id": cex.property_id,
            "rfc": prop.rfc if prop else "",
            "description": (prop.statement if prop else "") + f" [{reason}]",
            "trace": cex.events,
            "observed_outputs": cex.outputs,
            "source_locations": list(cex.source_locations),
            "evidence": (extra_evidence or []) + [
                f"cex:{cex.id}",
                f"replay:{(cex.replay or {}).get('log', '')}",
            ] + ([] if confirmed_by == "replay" else
                 ["no-validation ablation: claimed from model prediction, "
                  "no replay executed (backlog 2.6)"]),
            "replay_summary": (cex.replay or {}).get("log", ""),
            "status": ("confirmed-by-replay" if confirmed_by == "replay"
                       else "claimed-without-replay"),
            "confirmed_by": confirmed_by,
        }
        defects.append(defect)
        self._defects_by_key[key] = defect
        self.evidence.add("replay", location=f"defect:{defect['id']}",
                          content=f"{defect['description']} trace={cex.events} "
                                  f"observed={cex.outputs}")
        return defect


def yaml_safe(fh) -> Dict[str, Any]:
    import yaml

    return yaml.safe_load(fh) or {}
