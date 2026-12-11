"""Run the bounded Mealy skeleton for an SSH cell.

When the full paper-mode L* observation table does not close within the
campaign budget, this produces a disclosed ``status="bounded"`` machine
over the standard handshake alphabet instead of inventing states/edges.
"""

from __future__ import annotations

import json
import os


def run_bounded(target, out_dir: str, depth: int = 1) -> dict:
    from refinefsm.paper.learn import bounded_machine

    names = list(target.sigma0())
    sul = target.learning_sul(names)
    result = bounded_machine(sul, names, depth=depth)
    result["target"] = str(getattr(target, "name", "unknown")) + "-bounded"
    result["cell"] = getattr(target, "cell", "")
    result["protocol"] = getattr(target, "protocol", "")
    result["role"] = getattr(target, "role", "")
    learn_dir = os.path.join(out_dir, "learn")
    os.makedirs(learn_dir, exist_ok=True)
    with open(os.path.join(learn_dir, "bounded_machine.json"), "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
    with open(os.path.join(out_dir, "versions.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"target": result["target"],
                   "protocol": result["protocol"],
                   "role": result["role"], "status": "bounded",
                   "note": result["note"],
                   "bounded_depth": result["bounded_depth"]}, fh,
                  indent=1, sort_keys=True)
    with open(os.path.join(out_dir, "RESULTS.md"), "w",
              encoding="utf-8") as fh:
        fh.write(f"# {result['cell']} paper-method cell\n\n")
        fh.write("- protocol/role: "
                 f"{result['protocol']}/{result['role']}\n")
        fh.write(f"- status: **{result['status']}** "
                 f"(bounded depth {result['bounded_depth']})\n")
        fh.write(f"- alphabet symbols: {len(names)}\n")
        fh.write(f"- states: {len(result['states'])}\n")
        fh.write(f"- edges: {len(result['edges'])}\n")
        fh.write(f"- runs: {result['runs']}\n")
        fh.write(f"- note: {result['note']}\n")
    return result
