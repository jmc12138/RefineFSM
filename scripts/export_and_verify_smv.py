"""Export all RefineFSM learned protocol state machines to NuSMV (.smv) models
and optionally invoke real NuSMV 2.x unbounded BDD verification (`check_ltlspec`).

Supports:
  - artifacts/2026-11-11-paper-v3/*/learn/machine.json (full L* models)
  - artifacts/2026-11-11-paper-v3/*-bounded/learn/bounded_machine.json (bounded SSH models)
  - artifacts/2026-10-19-w*-*/machines.json (TLS 1.3 post-hs / RFC / padding / 0-RTT models)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from refinefsm.paper.smv_export import (  # noqa: E402
    LTLProperty,
    export_mealy_to_smv,
    run_nusmv,
)


def _normalize_w_machine(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a 2026-10-19-w* machine entry into standard Mealy dict format."""
    states = list(entry.get("states") or [])
    init_st = str(entry.get("initial_state") or entry.get("initial") or "q0")
    edges = []
    for e in entry.get("edges") or []:
        if isinstance(e, dict):
            edges.append({
                "from": str(e.get("from", e.get("src", "q0"))),
                "class": str(e.get("class", e.get("symbol", e.get("input", "")))),
                "to": str(e.get("to", e.get("dst", "q0"))),
                "output": e.get("output", e.get("out", "")),
            })
        elif isinstance(e, (list, tuple)) and len(e) >= 4:
            edges.append({
                "from": str(e[0]),
                "class": str(e[1]),
                "to": str(e[2]),
                "output": e[3],
            })
    if not states and edges:
        s = set()
        for e in edges:
            s.add(e["from"])
            s.add(e["to"])
        states = sorted(s)
    return {"initial_state": init_st, "states": states, "edges": edges}


def _protocol_of(name: str) -> str:
    low = name.lower()
    if "ssh" in low:
        return "ssh"
    if "tls13" in low or "w8" in low or "w9" in low or "w16" in low or "w19" in low:
        return "tls13"
    return "tls12"


def collect_machines(artifacts_root: str) -> List[Tuple[str, str, Dict[str, Any], str]]:
    """Return list of (model_id, protocol, machine_dict, source_relpath)."""
    out: List[Tuple[str, str, Dict[str, Any], str]] = []
    v3_dir = os.path.join(artifacts_root, "2026-11-11-paper-v3")
    if os.path.isdir(v3_dir):
        for p in sorted(glob.glob(os.path.join(v3_dir, "*", "learn", "*.json"))):
            fname = os.path.basename(p)
            if fname not in ("machine.json", "bounded_machine.json"):
                continue
            cell = os.path.basename(os.path.dirname(os.path.dirname(p)))
            data = json.load(open(p, encoding="utf-8"))
            if not data or not data.get("edges"):
                continue
            out.append((
                f"v3_{cell}",
                _protocol_of(cell),
                data,
                os.path.relpath(p, artifacts_root),
            ))

    for p in sorted(glob.glob(os.path.join(artifacts_root, "2026-10-19-w*", "machines.json"))):
        wave = os.path.basename(os.path.dirname(p))
        entries = json.load(open(p, encoding="utf-8"))
        if isinstance(entries, list):
            for idx, entry in enumerate(entries):
                if not isinstance(entry, dict) or not entry.get("edges"):
                    continue
                tgt = str(entry.get("target", f"m{idx}"))
                mid = f"{wave}_{tgt}".replace("-", "_").replace(".", "_")
                out.append((
                    mid,
                    _protocol_of(wave),
                    _normalize_w_machine(entry),
                    os.path.relpath(p, artifacts_root) + f"[{idx}]",
                ))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=os.path.join(_ROOT, "artifacts"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--nusmv-bin", default="")
    ap.add_argument("--extra-machine", action="append", default=[],
                    help="Optional extra JSON machine as name:protocol:path")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    machines = collect_machines(args.artifacts)
    for spec in args.extra_machine:
        mname, mproto, mpath = spec.split(":", 2)
        data = json.load(open(mpath, encoding="utf-8"))
        machines.append((mname, mproto, data, mpath))

    manifest: List[Dict[str, Any]] = []
    for mid, proto, machine, src in machines:
        safe_id = mid.replace("-", "_")
        res = export_mealy_to_smv(machine, name=safe_id, protocol=proto)
        smv_path = os.path.join(args.out_dir, f"{safe_id}.smv")
        with open(smv_path, "w", encoding="utf-8") as fh:
            fh.write(res.smv_text)

        row: Dict[str, Any] = {
            "model_id": safe_id,
            "protocol": proto,
            "source": src,
            "smv_file": os.path.basename(smv_path),
            "mealy_states": res.n_mealy_states,
            "mealy_edges": res.n_mealy_edges,
            "alphabet_size": res.n_alphabet,
            "outputs": res.n_outputs,
            "sigma_values": res.n_sigma_values,
            "var_domains": {k: len(v) for k, v in res.var_domains.items()},
        }
        if args.nusmv_bin:
            nres = run_nusmv(smv_path, nusmv_bin=args.nusmv_bin)
            log_path = os.path.join(args.out_dir, f"{safe_id}.nusmv.log")
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(nres.raw_stdout)
                if nres.raw_stderr:
                    fh.write("\n--- STDERR ---\n" + nres.raw_stderr)
            row["nusmv"] = nres.to_dict()
        manifest.append(row)

    summary_path = os.path.join(args.out_dir, "nusmv_verification_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Exported {len(manifest)} SMV models to {args.out_dir}")
    if args.nusmv_bin:
        ok_rc = sum(1 for r in manifest if r.get("nusmv", {}).get("returncode") == 0)
        eq_ok = sum(1 for r in manifest if r.get("nusmv", {}).get("past_future_equivalent"))
        print(f"NuSMV verified: {ok_rc}/{len(manifest)} exit=0, "
              f"past==future==monitor equivalent: {eq_ok}/{len(manifest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
