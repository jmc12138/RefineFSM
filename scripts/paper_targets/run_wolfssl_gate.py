"""Run the paper-method campaign on the wolfSSL TLS 1.2 cell.

Usage (inside the refinefsm-docker WSL distro):
    python3 scripts/paper_targets/run_wolfssl_gate.py \
        --out artifacts/2026-11-11-paper-v3/wolfssl-tls12
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
sys.path.insert(0, _HERE)

from refinefsm.paper.campaign import CampaignConfig, run_target  # noqa: E402
from refinefsm.paper.compliance import RulePack  # noqa: E402
from wolfssl import WolfsslTls12Target  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="/root/c-work/harness_wolfssl_var")
    ap.add_argument("--cert", default=(
        "/root/c-work/wolfssl-5.9.4-stable/certs/server-cert.pem"))
    ap.add_argument("--key", default=(
        "/root/c-work/wolfssl-5.9.4-stable/certs/server-key.pem"))
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "wolfssl-tls12"))
    ap.add_argument("--rules", default=os.path.join(
        _ROOT, "configs", "paper_rules", "tls12.json"))
    ap.add_argument("--max-runs", type=int, default=2_000_000)
    ap.add_argument("--max-rounds", type=int, default=32)
    ap.add_argument("--conformance-depth", type=int, default=2)
    ap.add_argument("--conformance-words", type=int, default=500)
    ap.add_argument("--max-probes", type=int, default=256)
    ap.add_argument("--reference-depth", type=int, default=0)
    args = ap.parse_args()

    target = WolfsslTls12Target(
        args.binary, args.cert, args.key,
        sigma0=["clienthello", "cke", "ccs", "finished_enc",
                "alert_close"],
        q0={"q0": (), "q1": ("clienthello",),
            "q2": ("clienthello", "cke")})
    if getattr(args, "reference_depth", 0) > 0:
        from reference_run import run_reference
        result = run_reference(target, args.out,
                               args.reference_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    rules = RulePack.load(args.rules)
    config = CampaignConfig(
        target="wolfssl-5.9.4", protocol="tls12", role="server",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds,
        conformance_depth=args.conformance_depth,
        conformance_max_words=args.conformance_words,
        partition_max_probes=args.max_probes,
        solve_all_fields=False,
        compliance_fields=(("clienthello", "record_type"),
                           ("clienthello", "handshake_type"),
                           ("ccs", "record_type")),
        n_random=1, n_multi=1,
        notes=("gate scope: q0/q1/q2, 5-symbol Sigma0; "
               "record-type 0xff silent-handling check",))
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
