"""Build a single-annotator standard-alphabet reference set for a cell.

The paper's final $V_{\\text{reach}}^{\\text{ref}}$ is annotated by two
researchers from the RFC and source.  This runner is the disclosed first
instance: it enumerates all standard-handshake words up to a depth,
records the projected state-variable snapshot after each word (fresh
session), and stores the distinct combinations.  It uses only the standard
alphabet, so it is independent of the representative construction and of
the learner's v_trig.  When the cell already has
``coverage/v_trig.json``, the Eq. cov is computed and written to
``coverage/cov.json``.

Usage via any SSH/TLS runner:
  ... --reference-depth 2 --out <existing cell dir>
"""

from __future__ import annotations

import itertools
import json
import os


def run_reference(target, out_dir: str, depth: int = 2,
                  max_words: int = 20000) -> dict:
    names = list(target.sigma0())
    sul = target.learning_sul(names)
    seen = {}
    words = 0
    q0 = getattr(target, "q0_accesses", None)
    deep = []
    if callable(q0):
        for acc in q0().values():
            deep.append(tuple(acc))
            for sym in names:
                deep.append(tuple(acc) + (sym,) * 3)
    for k in range(0, depth + 1):
        for word in itertools.product(names, repeat=k):
            words += 1
            if words > max_words:
                break
            obs = sul.run_sequence(list(word))
            last = obs[-1] if obs else {}
            sigma = (str(last.get("var", ""))
                     if isinstance(last, dict) else "")
            if not sigma:
                continue
            if sigma not in seen:
                seen[sigma] = {
                    "id": f"sa-{len(seen) + 1:03d}",
                    "sigma": sigma,
                    "vars": {},
                    "source": (f"standard-alphabet words depth<={depth}"),
                    "witness": list(word),
                }
    # BF-style deep contexts: each standard q0 access and access+symbol^3.
    for word in deep:
        words += 1
        if words > max_words:
            break
        obs = sul.run_sequence(list(word))
        last = obs[-1] if obs else {}
        sigma = (str(last.get("var", ""))
                 if isinstance(last, dict) else "")
        if sigma and sigma not in seen:
            seen[sigma] = {
                "id": f"sa-{len(seen) + 1:03d}",
                "sigma": sigma,
                "vars": {},
                "source": "q0 access + symbol^3 (BF-style)",
                "witness": list(word),
            }
    payload = {
        "target": getattr(target, "name", "unknown"),
        "cell": getattr(target, "cell", ""),
        "protocol": getattr(target, "protocol", ""),
        "role": getattr(target, "role", ""),
        "status": "single-annotator-standard-alphabet",
        "note": ("standard-handshake words up to the stated depth; "
                 "independent of the representative construction and the "
                 "learner v_trig; the final two-annotator RFC/source set "
                 "remains pending"),
        "depth": int(depth),
        "combinations": sorted(seen.values(), key=lambda x: x["id"]),
    }
    ref_dir = os.path.join(out_dir, "references")
    os.makedirs(ref_dir, exist_ok=True)
    ref_path = os.path.join(ref_dir, "reference.json")
    with open(ref_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
    result = {"reference": ref_path, "combinations": len(seen),
              "words": min(words, max_words),
              "runs": getattr(sul, "runs", None)}
    vpath = os.path.join(out_dir, "coverage", "v_trig.json")
    if os.path.exists(vpath):
        try:
            import paper_reach_ref as rr
            trig = rr.load_vtrig(vpath)
            cov = rr.coverage(trig["v_trig"], {c["sigma"]: c
                                               for c in seen.values()})
            cov.update({"target": payload["target"],
                        "cell": payload["cell"],
                        "reference_status": payload["status"]})
            os.makedirs(os.path.join(out_dir, "coverage"), exist_ok=True)
            with open(os.path.join(out_dir, "coverage", "cov.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(cov, fh, indent=1, sort_keys=True)
            result["cov"] = cov.get("cov")
            result["cov_missing"] = cov.get("missing")
            result["cov_path"] = os.path.join(out_dir, "coverage",
                                             "cov.json")
        except Exception as exc:  # noqa: BLE001
            result["cov_error"] = f"{type(exc).__name__}: {exc}"
    return result
