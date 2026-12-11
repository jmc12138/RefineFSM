#!/usr/bin/env python3
"""Verify all exported Kripke `.smv` models and legacy STS `.smv` models with real NuSMV.

Usage:
    python3 smv_models/verify_all_smv.py --nusmv-bin /path/to/NuSMV
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from refinefsm.paper.smv_export import run_nusmv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nusmv-bin", default="NuSMV")
    ap.add_argument("--out-json", default=os.path.join(HERE, "nusmv_real_results.json"))
    args = ap.parse_args()

    results = []
    smv_files = sorted(glob.glob(os.path.join(HERE, "*.smv")))
    for p in smv_files:
        r = run_nusmv(p, nusmv_bin=args.nusmv_bin)
        with open(p + ".nusmv.log", "w", encoding="utf-8") as fh:
            fh.write(r.raw_stdout + ("\n--- STDERR ---\n" + r.raw_stderr if r.raw_stderr else ""))
        d = r.to_dict()
        d["smv_path"] = os.path.basename(p)
        results.append(d)
        verdicts = {s["name"]: s["verdict"] for s in d["specs"]}
        print(f"{d['smv_path']:50s} rc={d['returncode']} reach={str(d['reachable_states']):6s} "
              f"diam={str(d['diameter']):3s} eq={str(d['past_future_equivalent']):5s} "
              f"t={d['wall_seconds']:.3f}s {verdicts}")

    legacy_results = []
    leg_dir = os.path.join(HERE, "legacy_eight_pin")
    if os.path.isdir(leg_dir):
        for p in sorted(glob.glob(os.path.join(leg_dir, "*.smv"))):
            cmd = [args.nusmv_bin, "-source", "/dev/stdin", p]
            proc = subprocess.run(
                cmd, input="go\nprint_reachable_states\nquit\n",
                text=True, capture_output=True, timeout=60,
            )
            with open(p + ".nusmv.log", "w", encoding="utf-8") as fh:
                fh.write(proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""))
            reach_line = next((l.strip() for l in proc.stdout.splitlines() if "reachable states:" in l), "")
            legacy_results.append({
                "smv_path": os.path.basename(p),
                "returncode": proc.returncode,
                "reachable_summary": reach_line,
            })
            print(f"[legacy] {os.path.basename(p):40s} rc={proc.returncode} | {reach_line}")

    payload = {
        "nusmv_version": results[0]["nusmv_version"] if results else "",
        "kripke_models_count": len(results),
        "kripke_models_rc0": sum(1 for r in results if r["returncode"] == 0),
        "kripke_past_future_equiv": sum(1 for r in results if r["past_future_equivalent"]),
        "kripke_models": results,
        "legacy_eight_pin": legacy_results,
    }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved {args.out_json} ({payload['kripke_models_rc0']}/{payload['kripke_models_count']} rc=0, "
          f"{payload['kripke_past_future_equiv']}/{payload['kripke_models_count']} past==future==monitor)")
    return 0 if payload["kripke_models_rc0"] == payload["kripke_models_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
