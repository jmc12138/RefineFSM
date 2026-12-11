"""Run the paper-method campaign on the Dropbear 2024.86 SSH cell.

On H200:
  DROPBEAR_DIR=/dropbear python3 scripts/paper_targets/run_dropbear_gate.py \
      --binary /dropbear/bin/harness_dropbear_v3_normal \
      --host-key /dropbear/keys/dropbear_ed25519_host_key \
      --host-public /dropbear/keys/dropbear_ed25519_host_key.public \
      --authorized-keys /dropbear/keys/authorized_keys \
      --out artifacts/2026-11-11-paper-v3/dropbear-ssh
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
    ap.add_argument("--dropbear-dir", default=os.environ.get(
        "DROPBEAR_DIR",
        os.path.join(_ROOT, "artifacts",
                     "2026-11-07-refinefsm-full-targets", "dropbear")))
    d = os.environ.get("DROPBEAR_DIR", "/dropbear")
    ap.add_argument("--binary", default=os.path.join(
        d, "bin", "harness_dropbear_v3_normal"))
    ap.add_argument("--host-key", default=os.path.join(
        d, "keys", "dropbear_ed25519_host_key"))
    ap.add_argument("--host-public", default=os.path.join(
        d, "keys", "dropbear_ed25519_host_key.public"))
    ap.add_argument("--authorized-keys", default=os.path.join(
        d, "keys", "authorized_keys"))
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "dropbear-ssh"))
    ap.add_argument("--rules", default="")
    ap.add_argument("--max-runs", type=int, default=1_000_000)
    ap.add_argument("--max-rounds", type=int, default=16)
    ap.add_argument("--max-probes", type=int, default=64)
    ap.add_argument("--reference-depth", type=int, default=0)
    ap.add_argument("--max-symbols", type=int, default=24)
    ap.add_argument("--bounded-depth", type=int, default=0)
    args = ap.parse_args()
    os.environ["DROPBEAR_DIR"] = args.dropbear_dir

    from refinefsm.paper.campaign import CampaignConfig, run_target
    from refinefsm.paper.compliance import RulePack
    from dropbear_target import DropbearPaperTarget

    target = DropbearPaperTarget(
        args.binary, args.host_key, args.host_public,
        args.authorized_keys,
        sigma0=["KexInit", "KexEcdhInit", "NewKeys",
                "ServiceRequest", "UserAuthPublicKeyQuery",
                "UserAuthPublicKeySigned", "ChannelOpenSession",
                "ChannelData"])
    if getattr(args, "bounded_depth", 0) > 0:
        from bounded_run import run_bounded
        result = run_bounded(target, args.out, args.bounded_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    if getattr(args, "reference_depth", 0) > 0:
        from reference_run import run_reference
        result = run_reference(target, args.out,
                               args.reference_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    rules = RulePack.load(args.rules) if args.rules else None
    config = CampaignConfig(
        target="dropbear", protocol="ssh", role="server",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds, conformance_depth=1,
        conformance_max_words=20, partition_max_probes=args.max_probes,
        solve_all_fields=False, max_symbols=args.max_symbols, n_random=1, n_multi=1,
        notes=("gate scope: q0..q3, 8-symbol happy-flow Sigma0, "
               f"{args.max_symbols}-symbol cap; Dropbear 2024.86 SSH; "
               "profile mutant battery as Fuzz, op-family as field"),)
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
