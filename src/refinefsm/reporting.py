"""ReportGenerator (doc 7.1): state graphs, evidence chains, statistics and
the reproduction manifest (experiments/runs.csv)."""

from __future__ import annotations

import csv
import datetime
import json
import os
from typing import Any, Dict, List, Optional

from .ir import Model, EvidenceStore, pred_to_str


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)


def write_jsonl(path: str, items: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")


def model_dot(model: Model) -> str:
    lines = ["digraph model {", "  rankdir=LR;"]
    for st in model.states:
        loc = ""
        if st.control_locations:
            c = st.control_locations[0]
            loc = f"\\n{c.function}:{c.line_start}"
        lines.append(f'  "{st.id}" [label="{st.id}{loc}"];')
    lines.append('  "ANY" [shape=box, style=dashed, label="any phase"];')
    for t in model.transitions:
        guard = pred_to_str(t.guard)
        outs = ",".join(t.output_events) if t.output_events else "-"
        upd = ",".join(f"{k}:{'/'.join(str(x) for x in v.values())}" for k, v in t.variable_updates.items())
        label = f"{t.input_event} [{guard}] / {outs}" + (f" / {upd}" if upd else "")
        status_color = {
            "violated_in_impl": "red", "verified": "green", "unvalidated": "orange",
        }.get(t.validation_status, "black")
        src = "ANY" if t.source_state == "*" else t.source_state
        dst = "ANY" if t.target_state == "*" else t.target_state
        lines.append(
            f'  "{src}" -> "{dst}" [label="{label}", color={status_color}];'
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def model_mermaid(model: Model) -> str:
    lines = ["```mermaid", "stateDiagram-v2"]
    for st in model.states:
        lines.append(f"    {st.id}: {st.id}")
    for t in model.transitions:
        guard = pred_to_str(t.guard)
        outs = ",".join(t.output_events) if t.output_events else "-"
        lines.append(f"    ANY --> ANY : {t.input_event} [{guard}] / {outs}")
    lines.append("```")
    return "\n".join(lines) + "\n"


def write_model(model: Model, run_dir: str) -> None:
    write_json(os.path.join(run_dir, f"model_v{model.version}.json"), model.to_dict())


def append_runs_csv(csv_path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = [
        "run_id", "ts", "target", "protocol", "implementation", "source_version",
        "iterations", "final_model_version", "final_model_hash",
        "states", "transitions", "counterexamples", "confirmed_defects",
        "audit_findings", "unresolved", "replay_runs", "reproduced_rate",
        "llm_calls", "backend", "model", "prompt_tokens", "completion_tokens",
        "duration_s", "tool_sha",
    ]
    exists = os.path.exists(csv_path)
    if exists:
        # one-time schema migration when columns were added: rewrite the
        # header and pad existing rows (values preserved, never dropped) so
        # appended rows parse column-aligned
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            header = fh.readline().rstrip("\r\n")
        if header.split(",") != fieldnames:
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh, restval=""))
            with open(csv_path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                for old in rows:
                    writer.writerow({k: old.get(k, "") for k in fieldnames})
    else:
        with open(csv_path, "a", encoding="utf-8", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fieldnames).writeheader()
    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writerow({k: row.get(k, "") for k in fieldnames})


class RunReporter:
    def __init__(self, run_dir: str, evidence: EvidenceStore) -> None:
        self.run_dir = run_dir
        self.evidence = evidence

    def write_all(self, artifacts: Dict[str, Any]) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        final_model: Model = artifacts["final_model"]
        write_model(final_model, self.run_dir)
        with open(os.path.join(self.run_dir, "model.dot"), "w", encoding="utf-8") as fh:
            fh.write(model_dot(final_model))
        with open(os.path.join(self.run_dir, "model.mmd"), "w", encoding="utf-8") as fh:
            fh.write(model_mermaid(final_model))
        write_jsonl(os.path.join(self.run_dir, "counterexamples.jsonl"),
                    [c.to_dict() for c in artifacts["counterexamples"]])
        write_jsonl(os.path.join(self.run_dir, "audit_findings.jsonl"),
                    [f.to_dict() for f in artifacts["audit_findings"]])
        write_jsonl(os.path.join(self.run_dir, "validation_runs.jsonl"),
                    artifacts["validation_runs"])
        write_json(os.path.join(self.run_dir, "defects.json"), artifacts["defects"])
        write_json(os.path.join(self.run_dir, "unresolved.json"), artifacts["unresolved"])
        write_json(os.path.join(self.run_dir, "evidence_chain.json"),
                   self.evidence.to_dicts())
        write_json(os.path.join(self.run_dir, "properties.json"),
                   [p.to_dict() for p in artifacts["properties"]])
        write_json(os.path.join(self.run_dir, "model_history.json"),
                   {"snapshots": artifacts["model_history"], "changelog": artifacts["changelog"]})
        write_json(os.path.join(self.run_dir, "build_notes.json"),
                   {"notes": artifacts["build_notes"]})
        write_json(os.path.join(self.run_dir, "stats.json"), artifacts["stats"])
        write_json(os.path.join(self.run_dir, "run_manifest.json"), artifacts["manifest"])
        self._summary_md(final_model, artifacts)

    def _summary_md(self, model: Model, a: Dict[str, Any]) -> None:
        stats = a["stats"]
        lines = [
            "# RefineFSM run report",
            "",
            f"- run: `{a['manifest']['run_id']}`  ({datetime.datetime.now().isoformat(timespec='seconds')})",
            f"- target: {a['manifest']['target']} ({a['manifest']['implementation']}, "
            f"commit {a['manifest']['source_version'].get('commit')})",
            f"- final model: v{model.version} `{model.version_hash}` "
            f"({len(model.states)} states, {len(model.transitions)} transitions)",
            "",
            "## Iteration history",
            "",
            "| version | hash | transitions |", "|---|---|---|",
        ]
        for s in a["model_history"]:
            lines.append(f"| v{s['version']} | `{s['hash']}` | {s['transitions']} |")
        lines += ["", "## Model changelog", ""]
        for c in a["changelog"]:
            if c.get("action") == "mark_status":
                # status marks do not create a version; they annotate the
                # current one (structural hash excludes validation_status)
                lines.append(f"- v{c['from_version']}: **mark_status** "
                             f"`{c.get('trace_id', '?')}` -> {c.get('status', '?')}")
                continue
            lines.append(f"- v{c['from_version']} -> v{c['to_version']}: **{c['action']}** "
                         f"on `{c.get('event', '?')}` guard `{c.get('guard', '')}` ({c.get('reason', '')})")
        lines += ["", "## Confirmed defects", ""]
        if a["defects"]:
            for d in a["defects"]:
                lines.append(f"- **{d['id']}** property `{d['property_id']}` ({d['rfc']}): "
                             f"{d['description']}")
                lines.append(f"  - replay: {d['replay_summary']}")
                lines.append(f"  - source: {', '.join(d['source_locations'])}")
        else:
            lines.append("- none")
        lines += ["", "## Audit findings (local differences, stored separately from the model)", ""]
        if a["audit_findings"]:
            for f in a["audit_findings"]:
                lines.append(f"- `{f.id}` {f.source_location}: {f.compliance_judgment} "
                             f"(future_effect={f.future_effect}, rfc={f.rfc_clause})")
        else:
            lines.append("- none")
        lines += ["", "## Unresolved", ""]
        if a["unresolved"]:
            for u in a["unresolved"]:
                lines.append(f"- {u.get('kind')}: {u.get('detail', '')}")
        else:
            lines.append("- none")
        lines += [
            "",
            "## Statistics",
            "",
            f"- counterexamples processed: {stats.get('counterexamples_total', 0)}",
            f"- confirmed defects: {stats.get('confirmed_defects', 0)}",
            f"- audit findings: {stats.get('audit_findings', 0)} "
            f"(compliant {stats.get('audit_compliant', 0)} / violation "
            f"{stats.get('audit_violation', 0)} / unresolved {stats.get('audit_unresolved', 0)})",
            f"- triage: {json.dumps(stats.get('triage', {}), ensure_ascii=False)}",
            f"- replay runs: {stats.get('replay_runs', 0)}, reproduced: {stats.get('replay_reproduced', 0)}",
            f"- LLM calls: {stats.get('llm_calls', 0)}",
            f"- model checker: {json.dumps(stats.get('checker', {}))}",
            "",
            "Model-check pass does not mean the real implementation is safe; "
            "defects are confirmed only by replay evidence (doc 6.6).",
            "",
        ]
        with open(os.path.join(self.run_dir, "summary.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
