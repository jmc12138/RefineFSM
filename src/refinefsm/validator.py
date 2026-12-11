"""Validator (doc 7.1 / stage 7): ordered validation of candidates and
counterexamples.

Check order (doc stage 7): source locations/variables -> static data-flow
influence (evidence gathering, not a gate) -> SMT/symbolic path feasibility
-> real program replay -> repeated replay consistency. Every failure is
logged with a failure category; nothing is silently swallowed. Non-replayable
does not mean safe (doc 7.4).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .code_index import CodeIndex
from .ir import Model, PredicateEngine, ValidationRun, pred_to_str, stable_hash


@dataclass
class ValidationResult:
    ok: bool
    failure_category: str = ""
    evidence: List[str] = field(default_factory=list)
    validation_run: Optional[ValidationRun] = None
    replay_trace: List[Dict[str, Any]] = field(default_factory=list)
    replayed: bool = False
    reproduced: bool = False


class Validator:
    def __init__(self, repo, index: CodeIndex, run_dir: str) -> None:
        self.repo = repo  # RepoAdapter
        self.index = index
        self.run_dir = run_dir
        self.replay_dir = os.path.join(run_dir, "replays")
        os.makedirs(self.replay_dir, exist_ok=True)
        self.runs: List[ValidationRun] = []

    # -- step 1: source anchoring ---------------------------------------------

    def check_source_locations(self, locations: List[str]) -> ValidationResult:
        missing = []
        for loc in locations:
            # locations are file:function:line; the file part may itself
            # contain colons (Windows drive letters), so split from the right
            parts = loc.rsplit(":", 2)
            # malformed location strings (no file:function shape) are mapping
            # failures, not silently-anchored entries
            if len(parts) < 2 or parts[1] not in self.index.functions:
                missing.append(loc)
        if missing:
            return ValidationResult(
                ok=False, failure_category="mapping-failed",
                evidence=[f"locations not in indexed scope: {missing}"],
            )
        return ValidationResult(ok=True, evidence=[f"all {len(locations)} locations anchored"])

    # -- step 2: static data-flow influence --------------------------------------

    def static_influence(self, var: str, functions: List[str]) -> ValidationResult:
        """Evidence gathering (NOT a gate): where ``var`` is written/read in
        the mapped functions and whether it crosses function boundaries. The
        pipeline records this evidence on the classification; it never
        re-routes one (a persistent-data classification with thin dataflow
        support proceeds to refinement regardless - the replay, not this
        check, is the arbiter)."""
        ev: List[str] = []
        for fname in functions:
            info = self.index.functions.get(fname)
            if info is None:
                continue
            if var in info.var_writes:
                ev.append(f"dataflow:{var} written in {fname}:{info.line_start}")
            if var in info.var_reads:
                ev.append(f"dataflow:{var} read in {fname}:{info.line_start}")
        touched = sorted(fn for fn in functions
                         if (self.index.functions.get(fn) and var in
                             self.index.functions[fn].var_reads +
                             self.index.functions[fn].var_writes))
        if len(touched) > 1:
            ev.append(f"dataflow:{var} crosses function boundaries: {','.join(touched)}")
        return ValidationResult(ok=bool(ev), evidence=ev,
                                failure_category="" if ev else "no-dataflow-evidence")

    # -- step 3: feasibility -------------------------------------------------------

    def feasibility(self, model: Model, engine: PredicateEngine, guard: Any) -> ValidationResult:
        sat = engine.sat(guard)
        if sat is None:
            return ValidationResult(ok=False, failure_category="feasibility-unknown",
                                    evidence=[f"guard {pred_to_str(guard)} undecided"])
        if sat is False:
            return ValidationResult(ok=False, failure_category="infeasible",
                                    evidence=[f"guard {pred_to_str(guard)} unsatisfiable over declared domains"])
        return ValidationResult(ok=True, evidence=[f"guard {pred_to_str(guard)} satisfiable"])

    # -- step 4 + 5: real replay, twice ----------------------------------------------

    def replay(self, events: List[Dict[str, Any]]) -> ValidationResult:
        """Convert abstract events to wire inputs via the target encoder and
        execute the target driver in a fresh subprocess, twice (doc 7.4: only
        repeatable evidence is marked reproduced)."""
        try:
            encoder = self.repo.encoder()
        except Exception as e:  # input generation failure is a category, not a crash
            run = self._record_run(events, result="error",
                                   failure_category=f"encoder-load-failed:{e}")
            return ValidationResult(ok=False, failure_category="encoder-load-failed",
                                    validation_run=run)
        records: List[bytes] = []
        for spec in events:
            try:
                rec = encoder(spec["event"], spec.get("fields", {}) or {})
            except Exception as e:
                run = self._record_run(events, result="error",
                                       failure_category=f"input-generation-failed:{spec['event']}:{e}")
                return ValidationResult(ok=False, failure_category="input-generation-failed",
                                        validation_run=run)
            if rec is None:
                run = self._record_run(events, result="error",
                                       failure_category=f"input-generation-failed:{spec['event']}")
                return ValidationResult(ok=False, failure_category="input-generation-failed",
                                        validation_run=run)
            records.append(rec)

        traces = []
        run_ids = []
        for attempt in range(2):
            # the file id must distinguish field valuations: all probes of a
            # property share one event NAME (three InvalidRecord probes with
            # reason=short/bad_type/over_max), so hashing only names made
            # later replays overwrite earlier probes' raw wire evidence
            run_id = f"vr-{stable_hash('replay-file', attempt, [(e['event'], e.get('fields', {}) or {}) for e in events])[:8]}"
            run_ids.append(run_id)
            input_path = os.path.join(self.replay_dir, f"{run_id}.input.json")
            output_path = os.path.join(self.replay_dir, f"{run_id}.output.jsonl")
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump({"records": [r.hex() for r in records]}, fh)
            try:
                proc = subprocess.run(
                    [sys.executable, self.repo.config.driver_script,
                     "--input", input_path, "--output", output_path],
                    capture_output=True, text=True,
                    timeout=self.repo.config.replay_timeout_s,
                )
            except subprocess.TimeoutExpired:
                run = self._record_run(events, result="error", failure_category="replay-timeout",
                                       log=f"run {run_id} timed out")
                return ValidationResult(ok=False, failure_category="replay-timeout", validation_run=run)
            if proc.returncode != 0:
                run = self._record_run(events, result="error", failure_category="replay-crash",
                                       log=proc.stderr[-2000:])
                return ValidationResult(ok=False, failure_category="replay-crash", validation_run=run)
            trace = []
            with open(output_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        trace.append(json.loads(line))
            traces.append(trace)

        reproduced = json.dumps(traces[0], sort_keys=True) == json.dumps(traces[1], sort_keys=True)
        obs_keys = list(getattr(self.repo.config, "observable_keys", None) or ["out", "error_code"])
        observable = [{k: s.get(k, "") for k in obs_keys} for s in traces[0]]
        run = self._record_run(events, result="pass", reproducible=reproduced, runs=2,
                               observable_trace=observable, log=f"runs {run_ids}")
        return ValidationResult(
            ok=True, validation_run=run, replay_trace=traces[0],
            replayed=True, reproduced=reproduced,
            evidence=[f"replay runs={run_ids} reproduced={reproduced} trace={observable}"],
        )

    def _record_run(self, events: List[Dict[str, Any]], result: str, failure_category: str = "",
                    reproducible: bool = False, runs: int = 0,
                    observable_trace: Optional[List[Dict[str, Any]]] = None,
                    log: str = "") -> ValidationRun:
        run = ValidationRun(
            id=f"vr-{stable_hash('replay', [e['event'] for e in events], result, len(self.runs))[:8]}",
            kind="replay",
            subject=json.dumps([e["event"] for e in events]),
            result=result,
            reproducible=reproducible,
            runs=runs,
            failure_category=failure_category,
            log=log,
            observable_trace=observable_trace or [],
            source_version=json.dumps(self.repo.manifest()["source_version"]),
            build_config=json.dumps(self.repo.manifest()["build_config"]),
        )
        self.runs.append(run)
        self._dump_run(run, events)
        return run

    def record_check(self, kind: str, subject: str, result: str,
                     failure_category: str = "", log: str = "") -> ValidationRun:
        """Persist a non-replay stage 7 step (source anchoring, feasibility,
        ...) as a ValidationRun so the ordered validation chain is fully
        logged, not only the replay tail (doc stage 7)."""
        run = ValidationRun(
            id=f"vr-{stable_hash(kind, subject, result, len(self.runs))[:8]}",
            kind=kind,
            subject=subject,
            result=result,
            failure_category=failure_category,
            log=log,
            source_version=json.dumps(self.repo.manifest()["source_version"]),
            build_config=json.dumps(self.repo.manifest()["build_config"]),
        )
        self.runs.append(run)
        self._dump_run(run, [])
        return run

    def _dump_run(self, run: ValidationRun, events: List[Dict[str, Any]]) -> None:
        path = os.path.join(self.replay_dir, f"{run.id}.run.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"run": run.to_dict(), "events": events}, fh, ensure_ascii=False, indent=1)

    def dump_all(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.runs]
