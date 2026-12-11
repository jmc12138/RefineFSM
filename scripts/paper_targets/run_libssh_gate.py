"""Run the paper-method campaign on the libssh 0.11.2 SSH cell.

On H200:
  LIBSSH_DIR=/libssh python3 scripts/paper_targets/run_libssh_gate.py \
      --binary /libssh/harness_libssh_v3 \
      --out artifacts/2026-11-11-paper-v3/libssh-ssh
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
    ap.add_argument("--libssh-dir", default=os.environ.get(
        "LIBSSH_DIR",
        os.path.join(_ROOT, "artifacts",
                     "2026-11-07-refinefsm-full-targets", "libssh")))
    d = os.environ.get("LIBSSH_DIR", "/libssh")
    ap.add_argument("--binary", default=os.path.join(
        d, "harness_libssh_v3"))
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "libssh-ssh"))
    ap.add_argument("--rules", default="")
    ap.add_argument("--max-runs", type=int, default=1_000_000)
    ap.add_argument("--max-rounds", type=int, default=16)
    ap.add_argument("--max-probes", type=int, default=64)
    ap.add_argument("--reference-depth", type=int, default=0)
    args = ap.parse_args()
    os.environ["LIBSSH_DIR"] = args.libssh_dir

    from refinefsm.paper.campaign import CampaignConfig, run_target
    from refinefsm.paper.compliance import RulePack
    from libssh_target import LibsshPaperTarget

    target = LibsshPaperTarget(
        args.binary,
        sigma0=["KexInit", "KexEcdhInit", "NewKeys",
                "ServiceRequest", "UserAuthPublicKeyQuery",
                "UserAuthPublicKeySigned", "ChannelOpenSession",
                "ChannelData"])
    if getattr(args, "reference_depth", 0) > 0:
        from reference_run import run_reference
        result = run_reference(target, args.out,
                               args.reference_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    rules = RulePack.load(args.rules) if args.rules else None
    config = CampaignConfig(
        target="libssh", protocol="ssh", role="server",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds, conformance_depth=1,
        conformance_max_words=20, partition_max_probes=args.max_probes,
        solve_all_fields=False, max_symbols=12, n_random=1, n_multi=1,
        notes=("gate scope: q0..q3, 8-symbol happy-flow Sigma0, "
               "12-symbol cap; libssh 0.11.2 SSH; profile mutant battery "
               "as Fuzz, op-family as field",))
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
