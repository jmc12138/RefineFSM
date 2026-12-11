"""Run the paper-method campaign on the GnuTLS 3.8.9 TLS 1.2 cell.

On H200:
  GNUTLS_DIR=/gnutls python3 scripts/paper_targets/run_gnutls_gate.py \
      --binary /gnutls/harness_gnutls_v3 \
      --cert /gnutls/certs/server-cert.pem \
      --key /gnutls/certs/server-key.pem \
      --out artifacts/2026-11-11-paper-v3/gnutls-tls12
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
    ap.add_argument("--gnutls-dir", default=os.environ.get(
        "GNUTLS_DIR",
        os.path.join(_ROOT, "artifacts",
                     "2026-11-07-refinefsm-full-targets", "gnutls")))
    ap.add_argument("--binary", default=os.path.join(
        os.environ.get("GNUTLS_DIR", "/gnutls"), "harness_gnutls_v3"))
    ap.add_argument("--cert", default=os.path.join(
        os.environ.get("GNUTLS_DIR", "/gnutls"),
        "certs", "server-cert.pem"))
    ap.add_argument("--key", default=os.path.join(
        os.environ.get("GNUTLS_DIR", "/gnutls"),
        "certs", "server-key.pem"))
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "gnutls-tls12"))
    ap.add_argument("--rules", default=os.path.join(
        _ROOT, "configs", "paper_rules", "tls12.json"))
    ap.add_argument("--max-runs", type=int, default=2_000_000)
    ap.add_argument("--max-rounds", type=int, default=32)
    ap.add_argument("--max-probes", type=int, default=128)
    ap.add_argument("--reference-depth", type=int, default=0)
    args = ap.parse_args()
    os.environ["GNUTLS_DIR"] = args.gnutls_dir

    from refinefsm.paper.campaign import CampaignConfig, run_target
    from refinefsm.paper.compliance import RulePack
    from gnutls_target import build_target

    target = build_target(args.binary, args.cert, args.key)
    if getattr(args, "reference_depth", 0) > 0:
        from reference_run import run_reference
        result = run_reference(target, args.out,
                               args.reference_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    rules = RulePack.load(args.rules)
    config = CampaignConfig(
        target="gnutls", protocol="tls12", role="server",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds, conformance_depth=2,
        conformance_max_words=500, partition_max_probes=args.max_probes,
        solve_all_fields=False,
        compliance_fields=(("clienthello", "record_type"),
                           ("clienthello", "handshake_type"),
                           ("ccs", "record_type")),
        n_random=1, n_multi=1,
        notes=("gate scope: q0/q1/q2, 8-symbol Sigma0; "
               "GnuTLS 3.8.9 TLS1.2",))
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
