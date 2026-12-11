"""Run the paper-method campaign on the wolfSSL TLS 1.3 cell.

Usage (WSL refinefsm-docker):
  python3 scripts/paper_targets/run_wolfssl13_gate.py \
      --out artifacts/2026-11-11-paper-v3/wolfssl-tls13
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary",
                    default="/root/c-work/harness_wolfssl_v3_13")
    ap.add_argument("--cert", default=(
        "/root/c-work/wolfssl-5.9.4-stable/certs/server-cert.pem"))
    ap.add_argument("--key", default=(
        "/root/c-work/wolfssl-5.9.4-stable/certs/server-key.pem"))
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "wolfssl-tls13"))
    ap.add_argument("--rules", default=os.path.join(
        _ROOT, "configs", "paper_rules", "tls13.json"))
    ap.add_argument("--max-runs", type=int, default=2_000_000)
    ap.add_argument("--max-rounds", type=int, default=32)
    ap.add_argument("--max-probes", type=int, default=64)
    ap.add_argument("--reference-depth", type=int, default=0)
    args = ap.parse_args()

    from wolfssl13 import WolfsslTls13Target
    from refinefsm.paper.campaign import CampaignConfig, run_target
    from refinefsm.paper.compliance import RulePack

    target = WolfsslTls13Target(
        args.binary, args.cert, args.key,
        sigma0=["clienthello_13", "ccs_compat", "finished_13",
                "appdata_13", "certificate_13", "certificate_request_13",
                "server_hello_13", "pha_cert_13", "pha_certverify_13",
                "pha_finished_13"],
        q0={"q0": (), "q1": ("clienthello_13",),
            "q2": ("clienthello_13", "ccs_compat"),
            "q3": ("clienthello_13", "ccs_compat", "finished_13")})
    if getattr(args, "reference_depth", 0) > 0:
        from reference_run import run_reference
        result = run_reference(target, args.out,
                               args.reference_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    rules = RulePack.load(args.rules)
    config = CampaignConfig(
        target="wolfssl-5.9.4", protocol="tls13", role="server",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds, conformance_depth=2,
        conformance_max_words=200, partition_max_probes=args.max_probes,
        solve_all_fields=False,
        compliance_fields=(("clienthello_13", "record_type"),
                           ("certificate_13", "handshake_type")),
        n_random=1, n_multi=1,
        notes=("gate scope: q0/q1/q2, 7-symbol Sigma0; wolfSSL 5.9.4 "
               "TLS1.3; record_type silent handling",))
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
