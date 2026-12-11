"""End-to-end orchestration for one paper-method cell.

Stages: V_state artifacts (optional) → Algorithm 1/2 → paper L* →
compliance → deterministic artifacts.

Artifact layout (never overwrites older campaigns):

    <out>/versions.json
    <out>/statevars/{extraction,selection,funnel}.json
    <out>/alphabet/{alphabet.json,b_records.jsonl}
    <out>/learn/{machine.json,conformance.json,history.json}
    <out>/comply/findings.json
    <out>/RESULTS.md
    <out>/SHA256SUMS

Every reported number must be recomputable from these files; incomplete
learning is written as a structured status, never as a fake machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .alphabuild import AlphabetBuilder
from .compliance import ComplianceChecker, RulePack
from .learn import PaperLStar
from .statevars import (Extraction, SelectionResult, VStateResult,
                        build_funnel)

__all__ = ["CampaignConfig", "CampaignResult", "run_target"]


@dataclass
class CampaignConfig:
    target: str
    protocol: str
    role: str
    out_dir: str
    rules: Optional[RulePack] = None
    extraction: Optional[Extraction] = None
    selection: Optional[SelectionResult] = None
    vstate: Optional[VStateResult] = None
    truth: Optional[Iterable[str]] = None
    max_runs: Optional[int] = None
    max_rounds: Optional[int] = None
    conformance_depth: int = 2
    conformance_max_words: int = 20000
    partition_max_probes: int = 256
    solve_all_fields: bool = False
    compliance_fields: tuple = ()
    max_symbols: int = 48
    max_states: int = 5000
    n_random: int = 4
    n_multi: int = 4
    notes: tuple = ()


@dataclass
class CampaignResult:
    config: CampaignConfig
    status: str
    alphabet: object
    learned: dict
    findings: list
    funnel: Optional[dict]
    artifacts: dict
    notes: tuple = field(default_factory=tuple)
    runtime: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"target": self.config.target,
                "protocol": self.config.protocol,
                "role": self.config.role, "status": self.status,
                "learn_status": self.learned.get("status"),
                "symbols": len(self.alphabet.symbols),
                "b_records": len(self.alphabet.b_records),
                "partitions": len(self.alphabet.partitions),
                "findings": len(self.findings),
                "violations": sum(1 for f in self.findings
                                  if f.verdict == "violation"),
                "funnel": self.funnel,
                "artifacts": self.artifacts,
                "runtime": self.runtime,
                "notes": list(self.notes)}


def _write_json(path: str, obj) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    return path


def _hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _learner_hash() -> str:
    try:
        import refinefsm.learner as learner_mod
        path = learner_mod.__file__
        return _hash_file(path)
    except Exception:
        return ""


class _TrigSul:
    """Learning-SUL wrapper that records every projected sigma seen.

    ``V_trig`` is the set of V_state value combinations reached during a
    run (paper RQ2); the wrapper delegates every other SUL attribute so
    the learner's budget/checkpoint machinery is unchanged.
    """

    def __init__(self, sul, sink) -> None:
        self._sul = sul
        self._sink = sink

    def run_sequence(self, seq):
        obs = self._sul.run_sequence(seq)
        for step in obs:
            if isinstance(step, dict):
                var = step.get("var")
                if var not in (None, ""):
                    self._sink.add(str(var))
        return obs

    def __getattr__(self, name):
        return getattr(self._sul, name)


def run_target(adapter, config: CampaignConfig) -> CampaignResult:
    out = config.out_dir
    os.makedirs(out, exist_ok=True)
    notes = list(config.notes)
    t_start = time.perf_counter()

    # -- V_state artifacts (if supplied by the driver) ------------------
    funnel = None
    t_vs = time.perf_counter()
    if config.extraction is not None or config.selection is not None \
            or config.vstate is not None:
        sv = os.path.join(out, "statevars")
        if config.extraction is not None:
            _write_json(os.path.join(sv, "extraction.json"),
                        config.extraction.to_dict())
        if config.selection is not None:
            _write_json(os.path.join(sv, "selection.json"),
                        config.selection.to_dict())
        if config.vstate is not None:
            _write_json(os.path.join(sv, "vstate.json"),
                        config.vstate.to_dict())
        if config.extraction is not None and config.selection is not None \
                and config.vstate is not None:
            funnel = build_funnel(config.extraction, config.selection,
                                  config.vstate, config.truth)
            _write_json(os.path.join(sv, "funnel.json"), funnel)
    else:
        _write_json(os.path.join(out, "statevars", "funnel.json"),
                    {"status": "not_run",
                     "note": "driver supplied no V_state artifacts"})
    statevars_s = time.perf_counter() - t_vs

    # -- Algorithm 1 + 2 ------------------------------------------------
    t_alpha = time.perf_counter()
    builder = AlphabetBuilder(
        adapter, max_symbols=config.max_symbols,
        partition_max_probes=config.partition_max_probes,
        solve_all_fields=config.solve_all_fields,
        compliance_fields=config.compliance_fields,
        n_random=config.n_random, n_multi=config.n_multi)
    alphabet = builder.run()
    alphabet_s = time.perf_counter() - t_alpha
    alpha_dir = os.path.join(out, "alphabet")
    _write_json(os.path.join(alpha_dir, "alphabet.json"),
                alphabet.to_dict())
    alphabet.b_records.write_jsonl(
        os.path.join(alpha_dir, "b_records.jsonl"))

    # -- paper L* -------------------------------------------------------
    t_learn = time.perf_counter()
    names = list(alphabet.sigma0) + [s.name for s in alphabet.symbols]
    learned = {"status": "blocked", "hypothesis": None,
               "conformance": None, "note": "adapter has no learning SUL"}
    learn_runs = None
    v_trig = set()
    for rec in alphabet.b_records:
        if rec.sigma_m:
            v_trig.add(str(rec.sigma_m))
    if callable(getattr(adapter, "learning_sul", None)):
        sul = _TrigSul(adapter.learning_sul(names), v_trig)
        pipe = PaperLStar(
            sul, names, max_runs=config.max_runs,
            max_rounds=config.max_rounds,
            conformance_depth=config.conformance_depth,
            conformance_max_words=config.conformance_max_words)
        learned = pipe.learn()
        learn_runs = getattr(sul, "runs", None)
        hyp0 = learned.get("hypothesis") or {}
        if len(hyp0.get("states", [])) > config.max_states:
            notes.append(
                f"machine state cap {config.max_states} exceeded: "
                f"{len(hyp0.get('states', []))} states; machine suppressed")
            learned = {"status": "incomplete", "hypothesis": None,
                       "conformance": None,
                       "note": "machine_state_cap",
                       "history": learned.get("history")}
        learn_dir = os.path.join(out, "learn")
        _write_json(os.path.join(learn_dir, "machine.json"),
                    learned.get("hypothesis") or {})
        _write_json(os.path.join(learn_dir, "conformance.json"),
                    learned.get("conformance") or {})
        _write_json(os.path.join(learn_dir, "history.json"),
                    learned.get("history") or [])
    else:
        notes.append("no learning_sul on adapter; machine skipped")
    learn_s = time.perf_counter() - t_learn

    # -- compliance -----------------------------------------------------
    t_comply = time.perf_counter()
    findings = []
    if config.rules is not None:
        checker = ComplianceChecker(config.rules, target=config.target)
        findings.extend(checker.check_records(alphabet.b_records,
                                              alphabet.partitions))
        hyp = learned.get("hypothesis") or {}
        if hyp.get("edges"):
            context_fn = getattr(adapter, "edge_context", None)
            if callable(context_fn):
                findings.extend(checker.check_machine(
                    hyp, context_fn=lambda e: context_fn(e, hyp)))
            else:
                findings.extend(checker.check_machine(hyp))
        findings.extend(checker.check_replay(adapter))
    else:
        notes.append("no rule pack; compliance skipped")
    _write_json(os.path.join(out, "comply", "findings.json"),
                [f.to_dict() for f in findings])
    comply_s = time.perf_counter() - t_comply
    total_s = time.perf_counter() - t_start
    hyp = learned.get("hypothesis") or {}
    runtime = {
        "statevars_s": round(statevars_s, 3),
        "alphabet_s": round(alphabet_s, 3),
        "learn_s": round(learn_s, 3),
        "comply_s": round(comply_s, 3),
        "total_s": round(total_s, 3),
        "alphabet_probes": alphabet.probes,
        "b_records": len(alphabet.b_records),
        "alphabet_symbols": len(alphabet.symbols),
        "learn_runs": learn_runs,
        "states": len(hyp.get("states", [])),
        "edges": len(hyp.get("edges", [])),
        "v_trig_size": len(v_trig),
    }
    _write_json(os.path.join(out, "runtime.json"), runtime)
    _write_json(os.path.join(out, "coverage", "v_trig.json"), {
        "target": config.target, "protocol": config.protocol,
        "cell": getattr(adapter, "cell", ""),
        "v_trig": sorted(v_trig),
        "size": len(v_trig),
        "source": "builder_probes+learning_runs",
    })

    # -- versions + results + checksums ---------------------------------
    version = {
        "target": config.target, "protocol": config.protocol,
        "role": config.role,
        "adapter": type(adapter).__name__,
        "restore_modes": alphabet.restore_modes,
        "learner_sha256": _learner_hash(),
        "python": sys.version,
        "platform": platform.platform(),
        "status": learned.get("status"),
        "notes": notes,
        "runtime": runtime,
    }
    _write_json(os.path.join(out, "versions.json"), version)
    status = learned.get("status", "unknown")
    if funnel is not None:
        status = f"{status}/vstate"
    result = CampaignResult(
        config=config, status=status, alphabet=alphabet,
        learned=learned, findings=findings, funnel=funnel,
        artifacts={}, notes=tuple(notes), runtime=runtime)
    md = [
        f"# {config.target} paper-method cell",
        "",
        f"- protocol/role: {config.protocol}/{config.role}",
        f"- restore modes: {alphabet.restore_modes}",
        f"- status: **{status}**",
        f"- alphabet symbols: {len(alphabet.symbols)}",
        f"- probes: {alphabet.probes}",
        f"- B records: {len(alphabet.b_records)}",
        f"- partitions: {len(alphabet.partitions)}",
        f"- learned states: "
        f"{len((learned.get('hypothesis') or {}).get('states', []))}",
        f"- findings: {len(findings)} "
        f"({sum(1 for f in findings if f.verdict == 'violation')} "
        "violations)",
        f"- runtime: statevars {runtime['statevars_s']}s, "
        f"alphabet {runtime['alphabet_s']}s, "
        f"learn {runtime['learn_s']}s, total {runtime['total_s']}s",
    ]
    if funnel is not None:
        md.append(f"- RQ1 funnel: {json.dumps(funnel, sort_keys=True)}")
    if notes:
        md.append("")
        md.append("## Notes")
        md.extend(f"- {n}" for n in notes)
    with open(os.path.join(out, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    # checksum every file in the cell
    files = []
    for root, _dirs, names_ in os.walk(out):
        for n in sorted(names_):
            if n == "SHA256SUMS":
                continue
            files.append(os.path.join(root, n))
    sums = {os.path.relpath(p, out): _hash_file(p) for p in sorted(files)}
    with open(os.path.join(out, "SHA256SUMS"), "w",
              encoding="utf-8") as fh:
        for rel, digest in sums.items():
            fh.write(f"{digest}  {rel}\n")
    result.artifacts = sums
    return result
